"""Training data quality, calibration, and pipeline management routes."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from flask import Blueprint, abort, jsonify, request

from src.dashboard.data_helpers import (
    _iter_samples,
    _latest_samples,
    _sample_by_id,
)
from src.dashboard.state import DATA, ROOT, TRAINING_LOG_FILE, TRAINING_PID_FILE

from src.dashboard.db import get_db, sync_samples_to_db, upsert_outcome

training_bp = Blueprint("training", __name__)


# ── Private helpers ────────────────────────────────────────────────────────────

def _sample_transcript_word_count(sample: dict) -> int:
    tx = (sample.get("transcript") or "").strip()
    if not tx:
        tx_path = sample.get("transcript_text_path")
        if tx_path:
            p = Path(tx_path)
            p_abs = p if p.is_absolute() else (ROOT / str(tx_path))
            if p_abs.exists():
                try:
                    tx = p_abs.read_text(encoding="utf-8").strip()
                except Exception:
                    tx = ""
    return len(re.findall(r"\b\w+\b", tx.lower())) if tx else 0


def _build_training_focus_report(samples: list[dict]) -> dict:
    dim_keys = [
        "problem", "solution", "market", "traction",
        "business_model", "team", "ask", "unique_insight",
    ]
    target = {
        "problem": 45.0, "solution": 45.0, "market": 40.0, "traction": 45.0,
        "business_model": 38.0, "team": 35.0, "ask": 35.0, "unique_insight": 30.0,
    }
    focus_advice = {
        "problem": "Collecter plus d'exemples avec douleur client concrète + coût explicite.",
        "solution": "Renforcer les patterns de différenciation produit (10x, mécanisme clair).",
        "market": "Ajouter des scripts contenant TAM/SAM/SOM et sizing quantifié.",
        "traction": "Prioriser des pitchs avec métriques users/revenue et croissance chiffrée.",
        "business_model": "Mieux couvrir pricing, plans, marge, CAC/LTV, payback.",
        "team": "Ajouter davantage de preuves d'expertise fondateurs (fit marché).",
        "ask": "Forcer la présence du ask: montant + usage des fonds + jalons.",
        "unique_insight": "Renforcer les signaux why-now, avantage défendable, insight unique.",
    }

    by_dim: dict[str, dict] = {}
    ranking: list[dict] = []

    transcript_words = [_sample_transcript_word_count(s) for s in samples]
    avg_words = round(sum(transcript_words) / len(transcript_words), 1) if transcript_words else 0.0
    short_tx_ratio = round(100.0 * sum(1 for w in transcript_words if w < 35) / len(transcript_words), 1) if transcript_words else 0.0

    for dim in dim_keys:
        vals = [
            float(v)
            for s in samples
            for v in [((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim)]
            if v is not None
        ]
        if not vals:
            by_dim[dim] = {"mean": None, "sample_count": 0, "target": target[dim],
                           "gap_to_target": None, "pct_below_target": None, "priority": "high"}
            ranking.append({"dimension": dim, "severity": 999.0, "reason": "no_data"})
            continue

        mean = sum(vals) / len(vals)
        gap = round(target[dim] - mean, 1)
        pct_below = round(100.0 * sum(1 for x in vals if x < target[dim]) / len(vals), 1)
        severity = max(0.0, gap) * (pct_below / 100.0)
        priority = "high" if severity >= 12 else ("medium" if severity >= 6 else "low")
        by_dim[dim] = {
            "mean": round(mean, 1), "sample_count": len(vals), "target": target[dim],
            "gap_to_target": gap, "pct_below_target": pct_below, "priority": priority,
        }
        ranking.append({"dimension": dim, "severity": round(severity, 2), "reason": "target_gap"})

    ranking.sort(key=lambda x: x["severity"], reverse=True)
    top_weak = ranking[:4]

    return {
        "weakest_dimensions": [
            {
                "dimension": r["dimension"], "severity": r["severity"],
                "advice": focus_advice.get(r["dimension"], "N/A"),
                "metrics": by_dim.get(r["dimension"], {}),
            }
            for r in top_weak
        ],
        "per_dimension": by_dim,
        "training_input_quality": {
            "avg_transcript_words": avg_words,
            "short_transcript_ratio_pct": short_tx_ratio,
        },
    }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if q <= 0:
        return float(min(values))
    if q >= 1:
        return float(max(values))
    ordered = sorted(float(v) for v in values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (1 - (pos - lo)) + ordered[hi] * (pos - lo)


def _best_binary_threshold(success_values: list[float], failure_values: list[float]) -> dict:
    if not success_values or not failure_values:
        return {"threshold": None, "balanced_accuracy": None,
                "precision": None, "recall": None, "specificity": None}

    pooled = sorted(set(float(v) for v in (success_values + failure_values)))
    if not pooled:
        return {"threshold": None, "balanced_accuracy": None,
                "precision": None, "recall": None, "specificity": None}

    best = {"threshold": pooled[0], "balanced_accuracy": -1.0,
            "precision": 0.0, "recall": 0.0, "specificity": 0.0}
    s_n = len(success_values)
    f_n = len(failure_values)

    for thr in pooled:
        tp = sum(1 for x in success_values if x >= thr)
        fp = sum(1 for x in failure_values if x >= thr)
        fn = s_n - tp
        tn = f_n - fp
        recall = tp / s_n if s_n else 0.0
        specificity = tn / f_n if f_n else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        bal_acc = (recall + specificity) / 2.0
        if bal_acc > best["balanced_accuracy"]:
            best = {"threshold": thr, "balanced_accuracy": bal_acc,
                    "precision": precision, "recall": recall, "specificity": specificity}

    return {
        "threshold": round(float(best["threshold"]), 1),
        "balanced_accuracy": round(float(best["balanced_accuracy"]) * 100.0, 1),
        "precision": round(float(best["precision"]) * 100.0, 1),
        "recall": round(float(best["recall"]) * 100.0, 1),
        "specificity": round(float(best["specificity"]) * 100.0, 1),
    }


def _build_metric_recommendation(success_values: list[float], failure_values: list[float]) -> dict:
    if not success_values:
        return {
            "recommended_min": None, "success_p20": None, "success_p50": None,
            "failure_p50": _percentile(failure_values, 0.5), "delta_median": None,
            "classifier": _best_binary_threshold(success_values, failure_values),
        }

    p20 = _percentile(success_values, 0.20)
    p50 = _percentile(success_values, 0.50)
    fail_p50 = _percentile(failure_values, 0.50)
    cls = _best_binary_threshold(success_values, failure_values)

    candidate = p20 if p20 is not None else p50
    thr = cls.get("threshold")
    if candidate is not None and thr is not None:
        candidate = (0.6 * float(candidate)) + (0.4 * float(thr))
    if candidate is not None and p50 is not None:
        candidate = min(float(candidate), float(p50))
    if candidate is not None and p20 is not None:
        candidate = max(float(candidate), float(p20))

    delta_median = None
    if p50 is not None and fail_p50 is not None:
        delta_median = round(float(p50) - float(fail_p50), 1)

    return {
        "recommended_min": round(float(candidate), 1) if candidate is not None else None,
        "success_p20": round(float(p20), 1) if p20 is not None else None,
        "success_p50": round(float(p50), 1) if p50 is not None else None,
        "failure_p50": round(float(fail_p50), 1) if fail_p50 is not None else None,
        "delta_median": delta_median,
        "classifier": cls,
    }


def _build_outcome_calibration_report(
    success_types: set[str],
    failure_types: set[str],
    min_samples_per_cohort: int = 8,
) -> dict:
    try:
        sync_samples_to_db(DATA)
    except Exception:
        pass

    db = get_db()
    # Supabase client: join outcomes with samples via foreign key relationship
    res = db.table("outcomes").select(
        "sample_id, outcome_type, samples!inner(vertical_score, substance_score, transcript_len, "
        "dim_problem, dim_solution, dim_market, dim_traction, dim_business_model, dim_team, dim_ask, dim_unique_insight)"
    ).not_.is_("samples.vertical_score", "null").execute()
    # Flatten the nested join result into a list of flat dicts
    rows = []
    for r in (res.data or []):
        s = r.get("samples") or {}
        rows.append({
            "sample_id": r.get("sample_id"),
            "outcome_type": r.get("outcome_type"),
            "vertical_score": s.get("vertical_score"),
            "substance_score": s.get("substance_score"),
            "transcript_len": s.get("transcript_len"),
            "dim_problem": s.get("dim_problem"),
            "dim_solution": s.get("dim_solution"),
            "dim_market": s.get("dim_market"),
            "dim_traction": s.get("dim_traction"),
            "dim_business_model": s.get("dim_business_model"),
            "dim_team": s.get("dim_team"),
            "dim_ask": s.get("dim_ask"),
            "dim_unique_insight": s.get("dim_unique_insight"),
        })

    if not rows:
        return {
            "status": "insufficient_data",
            "message": "No outcomes matched with scored samples in database.",
            "cohorts": {"success": 0, "failure": 0, "neutral": 0},
            "recommended_gates": None,
        }

    by_sample: dict[str, dict] = {}
    for row in rows:
        sid = str(row["sample_id"])
        entry = by_sample.setdefault(sid, {
            "sample_id": sid, "outcomes": set(),
            "vertical_score": row["vertical_score"], "substance_score": row["substance_score"],
            "transcript_len": row["transcript_len"],
            "dim_problem": row["dim_problem"], "dim_solution": row["dim_solution"],
            "dim_market": row["dim_market"], "dim_traction": row["dim_traction"],
            "dim_business_model": row["dim_business_model"], "dim_team": row["dim_team"],
            "dim_ask": row["dim_ask"], "dim_unique_insight": row["dim_unique_insight"],
        })
        entry["outcomes"].add(str(row["outcome_type"]))

    success_rows = [s for s in by_sample.values() if s["outcomes"].intersection(success_types)]
    failure_rows = [s for s in by_sample.values() if s["outcomes"].intersection(failure_types)]
    neutral_rows = [s for s in by_sample.values()
                    if not s["outcomes"].intersection(success_types)
                    and not s["outcomes"].intersection(failure_types)]

    if len(success_rows) < min_samples_per_cohort and len(failure_rows) < min_samples_per_cohort:
        return {
            "status": "insufficient_data",
            "message": "Not enough success/failure samples for stable calibration.",
            "cohorts": {"success": len(success_rows), "failure": len(failure_rows),
                        "neutral": len(neutral_rows), "min_required": min_samples_per_cohort},
            "recommended_gates": None,
        }

    provisional = len(failure_rows) < min_samples_per_cohort

    if len(success_rows) < min_samples_per_cohort:
        return {
            "status": "insufficient_data",
            "message": "Success cohort too small to derive robust minima.",
            "cohorts": {"success": len(success_rows), "failure": len(failure_rows),
                        "neutral": len(neutral_rows), "min_required": min_samples_per_cohort},
            "recommended_gates": None,
        }

    metrics = {
        "substance_score": ("min_substance_score", float),
        "transcript_len": ("min_transcript_words", int),
        "dim_problem": ("problem", float),
        "dim_solution": ("solution", float),
        "dim_traction": ("traction", float),
        "dim_market": ("market", float),
        "dim_business_model": ("business_model", float),
        "dim_team": ("team", float),
        "dim_ask": ("ask", float),
        "dim_unique_insight": ("unique_insight", float),
    }

    by_metric: dict[str, dict] = {}
    for field in metrics:
        s_vals = [float(r[field]) for r in success_rows if r.get(field) is not None]
        f_vals = [float(r[field]) for r in failure_rows if r.get(field) is not None]
        by_metric[field] = _build_metric_recommendation(s_vals, f_vals)

    core_mins = {
        "problem": max(15.0, float(by_metric["dim_problem"].get("recommended_min") or 15.0)),
    }

    recommended_substance = by_metric["substance_score"].get("recommended_min")
    recommended_words = by_metric["transcript_len"].get("recommended_min")
    if recommended_words is not None:
        recommended_words = int(round(float(recommended_words)))

    if recommended_substance is not None:
        recommended_substance = max(20.0, min(70.0, float(recommended_substance)))
    if recommended_words is not None:
        recommended_words = max(35, min(220, int(recommended_words)))
    core_mins = {k: max(15.0, min(50.0, float(v))) for k, v in core_mins.items()}

    return {
        "status": "provisional" if provisional else "ok",
        "message": ("Failure cohort too small; recommendations are success-cohort driven."
                    if provisional else "Calibrated using success and failure cohorts."),
        "cohorts": {
            "success": len(success_rows), "failure": len(failure_rows),
            "neutral": len(neutral_rows),
            "total_distinct_samples": len(by_sample),
            "success_types": sorted(success_types),
            "failure_types": sorted(failure_types),
            "min_required": min_samples_per_cohort,
        },
        "recommended_gates": {
            "min_substance_score": round(float(recommended_substance), 1) if recommended_substance is not None else None,
            "min_transcript_words": recommended_words,
            "enforce_core_criteria": True,
            "core_dimension_mins": {k: round(v, 1) for k, v in core_mins.items()},
        },
        "metric_details": by_metric,
    }


def _count_training_samples() -> dict[str, int]:
    counts: dict[str, int] = {}
    for raw_dir in sorted(DATA.glob("raw_training_*")):
        n = sum(1 for _ in raw_dir.rglob("*.sample.json"))
        if n:
            counts[raw_dir.name] = n
    return counts


def _assess_training_data_quality() -> dict:
    manifest_base = ROOT / "data" / "manifests"
    dim_keys = ["problem", "solution", "market", "traction",
                "business_model", "team", "ask", "unique_insight"]
    required_fields = ["sample_id", "audio_path", "transcript", "vertical"]

    splits_info: dict[str, dict] = {}
    for split in ["train", "val", "test"]:
        manifest_file = manifest_base / f"{split}.jsonl"
        if not manifest_file.exists():
            splits_info[split] = {
                "count": 0, "status": "missing", "warnings": ["Manifest file not found"],
                "bad_lines": 0, "missing_audio": 0, "missing_fields": {},
            }
            continue

        entries: list[dict] = []
        bad_lines = 0
        missing_audio = 0
        missing_fields: dict[str, int] = {}

        try:
            for raw_line in manifest_file.read_text(encoding="utf-8").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    entry = json.loads(raw_line)
                    entries.append(entry)
                    for field in required_fields:
                        if not entry.get(field):
                            missing_fields[field] = missing_fields.get(field, 0) + 1
                    audio = entry.get("audio_path")
                    if audio:
                        p = Path(audio)
                        audio_abs = p if p.is_absolute() else (ROOT / audio)
                        if not audio_abs.exists():
                            missing_audio += 1
                except Exception:
                    bad_lines += 1
        except Exception as exc:
            splits_info[split] = {
                "count": 0, "status": "error", "warnings": [str(exc)],
                "bad_lines": 0, "missing_audio": 0, "missing_fields": {},
            }
            continue

        count = len(entries)
        warnings: list[str] = []
        if bad_lines:
            warnings.append(f"{bad_lines} malformed JSON lines")
        if missing_audio:
            warnings.append(f"{missing_audio}/{count} entries have missing audio files")
        for field, n in missing_fields.items():
            if n:
                warnings.append(f"{n}/{count} entries missing '{field}'")

        status = "ok" if not warnings else (
            "error" if missing_audio > max(1, count * 0.1) else "warning"
        )
        splits_info[split] = {
            "count": count, "bad_lines": bad_lines, "missing_audio": missing_audio,
            "missing_fields": missing_fields, "status": status, "warnings": warnings,
        }

    samples = _latest_samples(_iter_samples())
    dim_variance: dict[str, dict] = {}
    for dim in dim_keys:
        vals = [
            float(v)
            for s in samples
            for v in [((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim)]
            if v is not None
        ]
        if len(vals) >= 2:
            mean = sum(vals) / len(vals)
            var = sum((x - mean) ** 2 for x in vals) / len(vals)
            sd = var ** 0.5
            cv = round((sd / mean) * 100.0, 1) if mean > 0 else 0.0
            dim_variance[dim] = {
                "mean": round(mean, 1), "stddev": round(sd, 1), "cv_pct": cv,
                "sample_count": len(vals),
                "consistency_grade": "A" if sd <= 4 else ("B" if sd <= 8 else ("C" if sd <= 14 else "D")),
            }

    total_warnings = sum(len(s.get("warnings", [])) for s in splits_info.values())
    critical_splits = sum(1 for s in splits_info.values() if s.get("status") == "error")
    quality_grade = "D" if critical_splits > 0 else ("C" if total_warnings > 3 else ("B" if total_warnings > 0 else "A"))

    return {
        "manifest_splits": splits_info,
        "yc_dimension_variance": dim_variance,
        "training_focus_report": _build_training_focus_report(samples),
        "total_samples": len(samples),
        "train_count": splits_info.get("train", {}).get("count", 0),
        "quality_grade": quality_grade,
        "total_warnings": total_warnings,
        "critical_splits": critical_splits,
        "assessed_at": int(time.time()),
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@training_bp.route("/api/training/data_quality")
def api_training_data_quality():
    return jsonify(_assess_training_data_quality())


@training_bp.route("/api/training/criteria_report")
def api_training_criteria_report():
    samples = _latest_samples(_iter_samples())
    coach_samples = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is not False]
    train_samples = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is False]
    return jsonify({
        "total_samples": len(samples),
        "coach_samples": len(coach_samples),
        "training_samples": len(train_samples),
        "global": _build_training_focus_report(samples),
        "coach_only": _build_training_focus_report(coach_samples),
        "training_only": _build_training_focus_report(train_samples),
        "generated_at": int(time.time()),
    })


@training_bp.route("/api/training/calibration_recommendations")
def api_training_calibration_recommendations():
    success_types_arg = str(request.args.get("success_types") or "pilot_success,funding_pass").strip()
    failure_types_arg = str(request.args.get("failure_types") or "rejection").strip()
    min_samples = int(request.args.get("min_samples", 8))

    success_types = {x.strip() for x in success_types_arg.split(",") if x.strip()}
    failure_types = {x.strip() for x in failure_types_arg.split(",") if x.strip()}

    if not success_types or not failure_types:
        return jsonify({"error": "success_types and failure_types must not be empty"}), 400

    report = _build_outcome_calibration_report(
        success_types=success_types,
        failure_types=failure_types,
        min_samples_per_cohort=max(1, min_samples),
    )
    report["generated_at"] = int(time.time())
    return jsonify(report)


@training_bp.route("/api/training/auto_label_outcomes", methods=["POST"])
def api_training_auto_label_outcomes():
    _LABEL_TO_OUTCOME = {
        "yc_accepted": "funding_pass", "shark_tank_deal": "funding_pass",
        "qvma_deal": "funding_pass", "dragons_den_deal": "funding_pass",
        "investor_rejection": "rejection",
    }

    try:
        sync_samples_to_db(DATA)
    except Exception:
        pass

    db = get_db()
    samples = _latest_samples(_iter_samples())
    created = skipped_existing = no_label = 0

    for sample in samples:
        training_label = str(sample.get("training_label") or "").strip()
        if not training_label or training_label not in _LABEL_TO_OUTCOME:
            no_label += 1
            continue

        outcome_type = _LABEL_TO_OUTCOME[training_label]
        sample_id = str(sample.get("sample_id") or "").strip()
        if not sample_id:
            no_label += 1
            continue

        existing_res = db.table("outcomes").select("id").eq("sample_id", sample_id).eq("outcome_type", outcome_type).limit(1).execute()
        if existing_res.data:
            skipped_existing += 1
            continue

        source = sample.get("source") or {}
        db.table("outcomes").insert({
            "sample_id": sample_id,
            "pilot_name": f"auto_{training_label}",
            "outcome_type": outcome_type,
            "outcome_date": "",
            "notes": f"Auto-labeled from: {source.get('title', '')[:80]}",
        }).execute()
        created += 1
    # No conn.commit() needed — Supabase client is HTTP-based, not transactional
    return jsonify({
        "status": "ok", "created": created,
        "skipped_existing": skipped_existing, "no_label": no_label,
        "total_scanned": len(samples),
        "message": (
            f"{created} outcomes created from training labels "
            f"({skipped_existing} already existed, {no_label} had no applicable label)."
        ),
    })


@training_bp.route("/api/training/yc_score_distribution")
def api_training_yc_score_distribution():
    samples = _latest_samples(_iter_samples())
    _POSITIVE_LABELS = {"yc_accepted", "shark_tank_deal", "qvma_deal", "dragons_den_deal"}
    _NEGATIVE_LABELS = {"investor_rejection"}
    ALL_DIMS = ["problem", "solution", "market", "traction",
                "business_model", "team", "ask", "unique_insight"]

    def _agg(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0, "mean": None, "p25": None, "p50": None, "p75": None}
        s = sorted(vals)
        n = len(s)
        def _p(q: float) -> float:
            pos = (n - 1) * q
            lo, hi = int(pos), min(int(pos) + 1, n - 1)
            return round(s[lo] * (1 - (pos - lo)) + s[hi] * (pos - lo), 1)
        return {"n": n, "mean": round(sum(vals) / n, 1),
                "p25": _p(0.25), "p50": _p(0.50), "p75": _p(0.75)}

    def _cohort_stats(cohort: list[dict]) -> dict:
        if not cohort:
            return {"n": 0}
        substance = [float(v) for s in cohort
                     for v in [((s.get("content_analysis") or {}).get("substance_score"))]
                     if v is not None]
        vertical = [float(v) for s in cohort for v in [s.get("vertical_score")] if v is not None]
        dim_means: dict[str, float | None] = {}
        for dim in ALL_DIMS:
            vals = [float(v) for s in cohort
                    for v in [((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim)]
                    if v is not None]
            dim_means[dim] = round(sum(vals) / len(vals), 1) if vals else None
        return {"n": len(cohort), "substance_score": _agg(substance),
                "vertical_score": _agg(vertical), "dimension_means": dim_means}

    accepted = [s for s in samples if s.get("training_label") in _POSITIVE_LABELS]
    rejected = [s for s in samples if s.get("training_label") in _NEGATIVE_LABELS]
    unlabeled = [s for s in samples if not s.get("training_label")]

    accepted_sub = [float((s.get("content_analysis") or {}).get("substance_score") or 0) for s in accepted]
    unlabeled_sub = [float((s.get("content_analysis") or {}).get("substance_score") or 0) for s in unlabeled]
    calibration_gap = None
    if accepted_sub and unlabeled_sub:
        calibration_gap = round(
            (sum(accepted_sub) / len(accepted_sub)) - (sum(unlabeled_sub) / len(unlabeled_sub)), 1
        )

    label_counts: dict[str, int] = {}
    for s in samples:
        lbl = s.get("training_label")
        if lbl:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

    by_label: dict[str, dict] = {}
    for lbl in sorted(_POSITIVE_LABELS | _NEGATIVE_LABELS):
        cohort = [s for s in samples if s.get("training_label") == lbl]
        if cohort:
            by_label[lbl] = _cohort_stats(cohort)

    return jsonify({
        "total_samples": len(samples), "label_counts": label_counts,
        "accepted_cohort": _cohort_stats(accepted),
        "rejected_cohort": _cohort_stats(rejected),
        "unlabeled_cohort": _cohort_stats(unlabeled),
        "by_label": by_label,
        "calibration_gap_substance": calibration_gap,
        "interpretation": (
            "If calibration_gap < 0, accepted pitches score LOWER than average — "
            "scoring engine is underscoring quality content (typical for EN demo day pitches). "
            "Run /api/training/auto_label_outcomes then /api/training/rescore_all to see the full gap."
        ),
        "generated_at": int(time.time()),
    })


@training_bp.route("/api/training/status")
def api_training_status():
    sample_counts = _count_training_samples()
    total_generated = sum(sample_counts.values())
    base = {"sample_counts_by_run": sample_counts, "total_generated": total_generated}

    if not TRAINING_PID_FILE.exists():
        return jsonify({**base, "status": "stopped", "pid": None, "message": "No training process running"})

    try:
        pid = int(TRAINING_PID_FILE.read_text().strip())
    except Exception:
        return jsonify({**base, "status": "error", "pid": None, "message": "Could not read PID file"})

    try:
        import psutil
        proc = psutil.Process(pid)
        uptime_sec = int(time.time() - proc.create_time())
        return jsonify({
            **base, "status": "running", "pid": pid, "uptime_sec": uptime_sec,
            "memory_mb": round(proc.memory_info().rss / 1024 / 1024, 1),
            "create_time": proc.create_time(),
        })
    except Exception:
        return jsonify({**base, "status": "stale_pid", "pid": pid,
                        "message": "Process not found (stale PID file)"})


@training_bp.route("/api/training/start", methods=["POST"])
def api_training_start():
    import subprocess
    payload = request.get_json(silent=True) or {}
    limit = min(int(payload.get("limit") or 100), 10000)

    raw_root_input = str(payload.get("raw_root") or f"data/raw_training_{int(time.time())}").strip()
    raw_root_resolved = (ROOT / raw_root_input).resolve()
    if not str(raw_root_resolved).startswith(str(DATA.resolve())):
        return jsonify({"error": "Invalid raw_root path"}), 400
    raw_root = str(raw_root_resolved.relative_to(ROOT))
    log_name = Path(raw_root).name

    if TRAINING_PID_FILE.exists():
        try:
            existing_pid = int(TRAINING_PID_FILE.read_text().strip())
            import psutil
            if psutil.pid_exists(existing_pid):
                return jsonify({"error": f"Training already running (PID {existing_pid})"}), 409
        except Exception:
            pass

    log_file = DATA / "sources" / f"pipeline_log_{log_name}.jsonl"
    script = ROOT / "src" / "scripts" / "populate_raw_from_youtube.py"
    if not script.exists():
        return jsonify({"error": "Pipeline script not found"}), 500

    cmd = [
        "c:/python313/python.exe", str(script),
        "--raw-root", str(ROOT / raw_root),
        "--limit", str(limit),
        "--log-file", str(log_file),
    ]
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT),
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.DETACHED_PROCESS if os.name == "nt" else 0,
        )
        TRAINING_PID_FILE.write_text(str(proc.pid))
        return jsonify({"status": "started", "pid": proc.pid, "raw_root": raw_root, "limit": limit})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@training_bp.route("/api/training/stop", methods=["POST"])
def api_training_stop():
    if not TRAINING_PID_FILE.exists():
        return jsonify({"status": "already_stopped", "message": "No PID file found"})

    try:
        pid = int(TRAINING_PID_FILE.read_text().strip())
    except Exception:
        TRAINING_PID_FILE.unlink(missing_ok=True)
        return jsonify({"status": "error", "message": "Could not read PID file"})

    try:
        import psutil
        proc = psutil.Process(pid)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        TRAINING_PID_FILE.unlink(missing_ok=True)
        return jsonify({"status": "stopped", "pid": pid})
    except Exception:
        TRAINING_PID_FILE.unlink(missing_ok=True)
        return jsonify({"status": "stopped", "pid": pid,
                        "message": "Process may have already exited"})


@training_bp.route("/api/training/generate_manifests", methods=["POST"])
def api_generate_manifests():
    import random
    payload = request.get_json(silent=True) or {}
    val_pct = float(payload.get("val_pct") or 10.0)
    test_pct = float(payload.get("test_pct") or 10.0)
    min_substance_score = float(payload.get("min_substance_score") or 20.0)
    min_transcript_words = int(payload.get("min_transcript_words") or 35)
    enforce_core_criteria = bool(payload.get("enforce_core_criteria", True))

    all_samples = _iter_samples()
    eligible = []
    filtered_stats = {"missing_audio": 0, "low_substance": 0,
                      "short_transcript": 0, "core_criteria_fail": 0}

    for s in all_samples:
        audio_p = s.get("audio_path")
        if not audio_p:
            filtered_stats["missing_audio"] += 1
            continue
        abs_p = ROOT / audio_p
        if not abs_p.exists():
            abs_p = ROOT / ("data/" + audio_p) if not audio_p.startswith("data/") else abs_p
        if abs_p.exists():
            substance = float(((s.get("content_analysis") or {}).get("substance_score") or 0.0))
            if substance < min_substance_score:
                filtered_stats["low_substance"] += 1
                continue
            tx_words = _sample_transcript_word_count(s)
            if tx_words < min_transcript_words:
                filtered_stats["short_transcript"] += 1
                continue
            if enforce_core_criteria:
                dims = ((s.get("content_analysis") or {}).get("dimensions") or {})
                core_hits = sum(1 for k in ("problem", "solution", "traction")
                                if float(dims.get(k) or 0.0) >= 15.0)
                if core_hits < 2:
                    filtered_stats["core_criteria_fail"] += 1
                    continue

            entry: dict = {
                "audio_path": audio_p, "sample_id": s.get("sample_id"),
                "vertical": s.get("vertical", "investor_pitch"),
            }
            tx_path = s.get("transcript_text_path")
            if tx_path:
                entry["transcript"] = tx_path
            eligible.append(entry)

    if not eligible:
        return jsonify({
            "error": "No eligible samples after quality gates",
            "filters": {"min_substance_score": min_substance_score,
                        "min_transcript_words": min_transcript_words,
                        "enforce_core_criteria": enforce_core_criteria},
            "filtered_stats": filtered_stats,
        }), 404

    random.seed(42)
    random.shuffle(eligible)
    n = len(eligible)
    n_val = max(1, int(n * val_pct / 100)) if n >= 10 else max(0, int(n * val_pct / 100))
    n_test = max(1, int(n * test_pct / 100)) if n >= 10 else max(0, int(n * test_pct / 100))
    n_train = n - n_val - n_test
    if n_train <= 0:
        n_train = max(1, n - 2)
        n_val = 1 if n >= 3 else 0
        n_test = n - n_train - n_val

    splits = {
        "train": eligible[:n_train],
        "val": eligible[n_train:n_train + n_val],
        "test": eligible[n_train + n_val:],
    }

    manifest_dir = DATA / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}
    for split_name, entries in splits.items():
        out_path = manifest_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for entry in entries:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        written[split_name] = len(entries)

    return jsonify({
        "status": "ok", "total_eligible": n,
        "filters": {"min_substance_score": min_substance_score,
                    "min_transcript_words": min_transcript_words,
                    "enforce_core_criteria": enforce_core_criteria},
        "filtered_stats": filtered_stats,
        "splits": written,
        "manifest_dir": str(manifest_dir.relative_to(ROOT).as_posix()),
    })


@training_bp.route("/api/training/logs")
def api_training_logs():
    if not TRAINING_LOG_FILE.exists():
        return jsonify({"entries": [], "total": 0, "message": "No training logs yet"})
    entries = []
    try:
        for line in TRAINING_LOG_FILE.read_text(encoding="utf-8").splitlines()[-50:]:
            if line.strip():
                entries.append(json.loads(line))
    except Exception as exc:
        return jsonify({"error": str(exc), "entries": []})
    return jsonify({"entries": entries, "total": len(entries)})


@training_bp.route("/api/training/rescore", methods=["POST"])
def api_training_rescore():
    try:
        from src.scripts.populate_raw_from_youtube import _content_analysis  # type: ignore
    except ImportError as e:
        return jsonify({"error": f"Cannot import scoring engine: {e}"}), 500

    updated = errors = skipped = 0

    for sample_path in DATA.rglob("*.sample.json"):
        try:
            raw = json.loads(sample_path.read_text(encoding="utf-8"))
        except Exception:
            errors += 1
            continue

        transcript = (raw.get("transcript") or "").strip()
        if not transcript:
            txt_path_rel = raw.get("transcript_text_path")
            if txt_path_rel:
                txt_path = (ROOT / txt_path_rel) if not Path(txt_path_rel).is_absolute() else Path(txt_path_rel)
                if txt_path.exists():
                    try:
                        transcript = txt_path.read_text(encoding="utf-8").strip()
                    except Exception:
                        pass
        if not transcript:
            skipped += 1
            continue

        try:
            content = _content_analysis(transcript)
        except Exception:
            errors += 1
            continue

        raw["content_analysis"] = {
            "substance_score": content.substance_score,
            "dimensions": {
                "problem": content.problem, "solution": content.solution,
                "market": content.market, "traction": content.traction,
                "business_model": content.business_model, "team": content.team,
                "ask": content.ask, "unique_insight": content.unique_insight,
            },
            "evidence": content.evidence if hasattr(content, "evidence") else {},
        }

        form_score = raw.get("form_score")
        if form_score is not None:
            raw["vertical_score"] = round(0.40 * float(form_score) + 0.60 * content.substance_score, 2)

        try:
            sample_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            updated += 1
        except Exception:
            errors += 1

    try:
        sync_samples_to_db(DATA)
    except Exception:
        pass

    return jsonify({
        "updated": updated, "skipped_no_transcript": skipped, "errors": errors,
        "message": f"Rescore complete: {updated} samples updated.",
    })
