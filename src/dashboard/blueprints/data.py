"""Data routes: samples, logs, stats, health, presentation, outcomes, media."""
from __future__ import annotations

import json
from pathlib import Path

from flask import Blueprint, abort, jsonify, request, send_file

from src.dashboard.data_helpers import (
    _collect_quality_reports,
    _coach_media_flags,
    _is_spoken_tts,
    _iter_logs,
    _iter_samples,
    _latest_samples,
    _load_manifest_info,
    _media_cloud_fetcher,
    _normalize_tts_engine,
    _normalize_video_engine,
    _to_media_ref,
)
from src.dashboard.db import get_correlation_stats, get_db, list_outcomes, sync_samples_to_db, upsert_outcome
from src.dashboard.state import DATA, ROOT
from src.av_model.cloud_storage import is_s3_uri

data_bp = Blueprint("data", __name__)


# ── Internal helper (used by presentation endpoint) ──────────────────────────

def _compute_health() -> dict:
    """Core health computation — returns dict (not a Response)."""
    samples = _latest_samples(_iter_samples())
    logs    = _iter_logs()

    total = len(samples)
    coach_samples         = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is not False]
    training_only_samples = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is False]
    coach_total    = len(coach_samples)
    training_count = len(training_only_samples)

    with_audio        = sum(1 for s in coach_samples if _coach_media_flags(s)[1])
    with_video        = sum(1 for s in coach_samples if _coach_media_flags(s)[0])
    with_spoken_audio = sum(
        1 for s in coach_samples
        if _coach_media_flags(s)[1]
        and _is_spoken_tts((s.get("agent_feedback") or {}).get("tts_engine") or s.get("tts_engine"))
    )

    status_counts: dict[str, int] = {}
    for s in samples:
        af     = s.get("agent_feedback") or {}
        status = (af.get("status") or "n/a").strip().lower()
        if status == "disabled":
            status = "analyse"
        status_counts[status] = status_counts.get(status, 0) + 1

    recent_logs    = logs[:200]
    recent_errors  = sum(1 for l in recent_logs if (l.get("status") or "").lower() == "error")
    recent_ok      = sum(1 for l in recent_logs if (l.get("status") or "").lower() == "ok")

    def _pct(v: int, b: int) -> float:
        return round(100.0 * v / b, 1) if b else 0.0

    coach_audio_coverage   = _pct(with_audio, coach_total)
    coach_video_coverage   = _pct(with_video, coach_total)
    spoken_audio_coverage  = _pct(with_spoken_audio, coach_total)
    recent_actionable      = recent_ok + recent_errors
    recent_success_rate    = _pct(recent_ok, recent_actionable) if recent_actionable else 100.0
    ok_status_pct          = _pct(status_counts.get("ok", 0), coach_total) if coach_total else 0.0

    reliability_index = round(
        0.40 * spoken_audio_coverage
        + 0.25 * coach_video_coverage
        + 0.20 * recent_success_rate
        + 0.15 * ok_status_pct,
        1,
    )
    reliability_grade = (
        "A" if reliability_index >= 85 else
        "B" if reliability_index >= 70 else
        "C" if reliability_index >= 55 else "D"
    )

    blockers = []
    if spoken_audio_coverage < 75: blockers.append("spoken_audio_coverage_low")
    if coach_video_coverage  < 75: blockers.append("coach_video_coverage_low")
    if recent_success_rate   < 90: blockers.append("recent_pipeline_error_rate_high")

    return {
        "total_samples":             total,
        "coach_samples":             coach_total,
        "training_data_samples":     training_count,
        "coach_audio_coverage_pct":  coach_audio_coverage,
        "coach_video_coverage_pct":  coach_video_coverage,
        "spoken_audio_coverage_pct": spoken_audio_coverage,
        "status_counts":             status_counts,
        "recent_logs_window":        len(recent_logs),
        "recent_ok_count":           recent_ok,
        "recent_error_count":        recent_errors,
        "recent_success_rate_pct":   recent_success_rate,
        "ok_status_pct":             ok_status_pct,
        "reliability_index":         reliability_index,
        "reliability_grade":         reliability_grade,
        "active_blockers":           blockers,
    }


def _presentation_payload() -> dict:
    samples      = _latest_samples(_iter_samples())
    health       = _compute_health()
    reports      = _collect_quality_reports()
    manifest_info = _load_manifest_info()

    latest = max(samples, key=lambda s: s.get("_created_ts") or 0) if samples else None
    latest_summary = None
    if latest:
        source = latest.get("source") or {}
        latest_summary = {
            "sample_id": latest.get("sample_id"),
            "run":       latest.get("_run"),
            "vertical":  latest.get("vertical"),
            "score":     latest.get("vertical_score"),
            "title":     source.get("title"),
            "channel":   source.get("channel"),
        }

    best_report = reports[0] if reports else None
    spoken_pct  = float(health.get("spoken_audio_coverage_pct") or 0.0)
    video_pct   = float(health.get("coach_video_coverage_pct")  or 0.0)
    success_pct = float(health.get("recent_success_rate_pct")   or 0.0)
    lipsync_conf = float(best_report.get("confidence") or 0.0) if best_report else 0.0

    checks = {
        "spoken_audio_ok":   {"pass": spoken_pct  >= 75.0, "value": spoken_pct,  "threshold": 75.0, "label": "Couverture voix parlée"},
        "coach_video_ok":    {"pass": video_pct   >= 75.0, "value": video_pct,   "threshold": 75.0, "label": "Couverture vidéo coach"},
        "pipeline_success_ok": {"pass": success_pct >= 90.0, "value": success_pct, "threshold": 90.0, "label": "Taux succès pipeline"},
        "lipsync_quality_ok": {"pass": lipsync_conf >= 0.30, "value": lipsync_conf, "threshold": 0.30, "label": "Qualité synchronisation lèvres"},
        "manifest_data_ok":  {"pass": manifest_info["status"] != "critical", "value": {"train": manifest_info["train"], "val": manifest_info["val"], "test": manifest_info["test"]}, "label": "Données manifest"},
    }
    all_pass = all(c.get("pass", False) for c in checks.values())

    return {
        "executive": {
            "ready_for_demo":      all_pass,
            "total_samples":       health.get("total_samples"),
            "reliability_index":   health.get("reliability_index"),
            "reliability_grade":   health.get("reliability_grade"),
            "active_blockers":     health.get("active_blockers") or [],
            "manifest":            manifest_info,
            "latest_sample":       latest_summary,
            "best_lipsync_report": best_report,
        },
        "checks":          checks,
        "quality_reports": reports,
        "summary_text":    f"{'✓ Prêt pour démo' if all_pass else '⚠ Vérifications requises'}: {health.get('reliability_grade', '?')} (Index: {health.get('reliability_index', 0)})",
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@data_bp.route("/api/samples")
def api_samples():
    samples = _latest_samples(_iter_samples())
    slim = []
    for s in samples:
        af = s.get("agent_feedback") or {}
        coach_audio_path = af.get("coach_audio_path") or s.get("coach_audio_path")
        coach_video_path = af.get("coach_response_path") or s.get("coach_response_path")
        tts_engine_raw   = af.get("tts_engine") or s.get("tts_engine", "n/a")
        video_engine_raw = af.get("video_engine") or s.get("video_engine", "n/a")
        tts_engine       = _normalize_tts_engine(tts_engine_raw)
        video_engine     = _normalize_video_engine(video_engine_raw)
        coach_video_exists, coach_audio_exists = _coach_media_flags(s)
        has_spoken_audio = coach_audio_exists and (tts_engine not in {"none", "tone_fallback"})
        slim.append({
            "sample_id":          s.get("sample_id", ""),
            "speaker_id":         s.get("speaker_id", ""),
            "vertical":           s.get("vertical", ""),
            "duration_seconds":   s.get("duration_seconds"),
            "vertical_score":     s.get("vertical_score"),
            "form_score":         s.get("form_score"),
            "general_scores":     s.get("general_scores", []),
            "status":             "analyse" if af.get("enabled") is False else af.get("status", "n/a"),
            "tts_engine":         tts_engine,
            "llm_engine":         af.get("llm_engine", "n/a"),
            "video_engine":       video_engine,
            "tts_engine_raw":     tts_engine_raw,
            "video_engine_raw":   video_engine_raw,
            "source":             s.get("source", {}),
            "quality":            (s.get("auto_labeling") or {}).get("quality", {}),
            "scores":             (s.get("auto_labeling") or {}).get("scores", {}),
            "congruence":         (s.get("auto_labeling") or {}).get("congruence", {}),
            "sections":           (s.get("auto_labeling") or {}).get("sections", []),
            "readiness_gate":     (s.get("auto_labeling") or {}).get("readiness_gate", {}),
            "accelerator_judgment": (s.get("auto_labeling") or {}).get("accelerator_judgment", {}),
            "content_analysis":   s.get("content_analysis", {}),
            "feedback_preview":   af.get("feedback_preview", {}),
            "feedback_timeline":  af.get("feedback_timeline", []),
            "has_coach_audio":    coach_audio_exists,
            "has_coach_video":    coach_video_exists,
            "has_spoken_coach_audio": has_spoken_audio,
            "coach_audio_path":   coach_audio_path,
            "coach_response_path": coach_video_path,
            "coach_audio":        _to_media_ref(coach_audio_path, "audio/wav"),
            "coach_video":        _to_media_ref(coach_video_path, "video/mp4"),
            "_run":               s.get("_run", ""),
            "_file":              s.get("_file", ""),
            "_created_ts":        s.get("_created_ts"),
        })
    return jsonify(slim)


@data_bp.route("/api/samples/<sample_id>")
def api_sample_detail(sample_id: str):
    samples = _iter_samples()
    matches = [s for s in samples if s.get("sample_id") == sample_id]
    if not matches:
        abort(404, f"sample {sample_id!r} not found")
    s = max(matches, key=lambda item: item.get("_created_ts") or 0)
    fb_json_path = s.get("agent_feedback", {}).get("feedback_json_path")
    if fb_json_path:
        fb_abs = ROOT / fb_json_path
        if fb_abs.exists():
            try:
                s["_coach_feedback_full"] = json.loads(fb_abs.read_text("utf-8"))
            except Exception:
                pass
    tx_path = s.get("transcript_text_path")
    if tx_path:
        tx_abs = ROOT / tx_path
        if tx_abs.exists():
            s["_transcript_preview"] = tx_abs.read_text("utf-8")
    af = s.get("agent_feedback") or {}
    s["coach_audio"] = _to_media_ref(af.get("coach_audio_path") or s.get("coach_audio_path"), "audio/wav")
    s["coach_video"] = _to_media_ref(af.get("coach_response_path") or s.get("coach_response_path"), "video/mp4")
    return jsonify(s)


@data_bp.route("/api/logs")
def api_logs():
    return jsonify(_iter_logs())


@data_bp.route("/api/stats")
def api_stats():
    samples = _latest_samples(_iter_samples())
    dim_keys = ["problem", "solution", "market", "traction", "business_model", "team", "ask", "unique_insight"]

    runs, engines, video_engines = {}, {}, {}
    for s in samples:
        r = s.get("_run", "unknown")
        runs[r] = runs.get(r, 0) + 1
        eng = _normalize_tts_engine((s.get("agent_feedback") or {}).get("tts_engine") or s.get("tts_engine"))
        engines[eng] = engines.get(eng, 0) + 1
        v_eng = _normalize_video_engine((s.get("agent_feedback") or {}).get("video_engine") or s.get("video_engine"))
        video_engines[v_eng] = video_engines.get(v_eng, 0) + 1

    scores     = [s.get("vertical_score") for s in samples if s.get("vertical_score") is not None]
    form_scores = [s.get("form_score") for s in samples if s.get("form_score") is not None]
    substance_scores = [
        (s.get("content_analysis") or {}).get("substance_score")
        for s in samples if (s.get("content_analysis") or {}).get("substance_score") is not None
    ]

    def _dim_avgs(lst: list) -> dict:
        avgs = {}
        for dim in dim_keys:
            vals = [((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim) for s in lst
                    if ((s.get("content_analysis") or {}).get("dimensions") or {}).get(dim) is not None]
            avgs[dim] = round(sum(vals) / len(vals), 1) if vals else None
        return avgs

    coach_s = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is not False]
    train_s = [s for s in samples if (s.get("agent_feedback") or {}).get("enabled") is False]

    def _avg_score(lst: list):
        v = [s.get("vertical_score") for s in lst if s.get("vertical_score") is not None]
        return round(sum(v) / len(v), 1) if v else None

    def _avg_sub(lst: list):
        v = [(s.get("content_analysis") or {}).get("substance_score") for s in lst
             if (s.get("content_analysis") or {}).get("substance_score") is not None]
        return round(sum(v) / len(v), 1) if v else None

    return jsonify({
        "total":          len(samples),
        "coach_count":    len(coach_s),
        "training_count": len(train_s),
        "runs":           runs,
        "tts_engines":    engines,
        "video_engines":  video_engines,
        "avg_score":      round(sum(scores) / len(scores), 1) if scores else None,
        "avg_score_coach":    _avg_score(coach_s),
        "avg_score_training": _avg_score(train_s),
        "max_score": max(scores) if scores else None,
        "min_score": min(scores) if scores else None,
        "avg_form_score":      round(sum(form_scores) / len(form_scores), 1) if form_scores else None,
        "avg_substance_score": round(sum(substance_scores) / len(substance_scores), 1) if substance_scores else None,
        "avg_substance_coach":    _avg_sub(coach_s),
        "avg_substance_training": _avg_sub(train_s),
        "yc_dimension_averages":         _dim_avgs(samples),
        "yc_dimension_averages_coach":   _dim_avgs(coach_s),
        "yc_dimension_averages_training": _dim_avgs(train_s),
    })


@data_bp.route("/api/health")
def api_health():
    import os
    payload = _compute_health()

    # Append container / adapter status (no external I/O — just class introspection).
    try:
        from src.adapters.container import container as _c
        payload["adapters"] = {
            "asr":        type(_c.asr).__name__,
            "llm":        type(_c.llm).__name__,
            "tts":        type(_c.tts).__name__,
            "user_repo":  type(_c.user_repo).__name__,
            "coach_repo": type(_c.coach_repo).__name__,
            "sample_repo": type(_c.sample_repo).__name__,
        }
        payload["openai_key_set"] = bool(os.environ.get("OPENAI_API_KEY", "").strip())
        payload["supabase_url_set"] = bool(os.environ.get("SUPABASE_URL", "").strip())
    except Exception as exc:
        payload["adapters"] = {"error": str(exc)}

    return jsonify(payload)


@data_bp.route("/api/presentation")
def api_presentation():
    return jsonify(_presentation_payload())


@data_bp.route("/api/outcomes", methods=["GET"])
def api_outcomes_list():
    try:
        limit = int(request.args.get("limit", 100))
        return jsonify({
            "correlation_stats": get_correlation_stats(),
            "rows":              list_outcomes(limit=limit),
            "total_rows":        len(list_outcomes(limit=limit)),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@data_bp.route("/api/outcomes", methods=["POST"])
def api_outcomes_add():
    import re
    body        = request.get_json(silent=True) or {}
    sample_id   = str(body.get("sample_id") or "").strip()
    outcome_type = str(body.get("outcome_type") or "").strip()
    if not sample_id or not outcome_type:
        return jsonify({"error": "sample_id and outcome_type are required"}), 400
    if not re.match(r"^[A-Za-z0-9_-]{4,120}$", sample_id):
        return jsonify({"error": "sample_id format invalid"}), 400
    valid_types = {"funding_pass", "interview", "rejection", "proposal", "pilot_started", "pilot_success"}
    if outcome_type not in valid_types:
        return jsonify({"error": f"outcome_type must be one of {sorted(valid_types)}"}), 400
    try:
        sync_samples_to_db(DATA)
        row_id = upsert_outcome(
            sample_id=sample_id,
            outcome_type=outcome_type,
            pilot_name=str(body.get("pilot_name") or ""),
            outcome_date=str(body.get("outcome_date") or ""),
            notes=str(body.get("notes") or ""),
        )
        return jsonify({"id": row_id, "status": "recorded"}), 201
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@data_bp.route("/api/db/sync", methods=["POST"])
def api_db_sync():
    try:
        result = sync_samples_to_db(DATA)
        return jsonify({**result, "message": f"Sync done: {result['inserted']} inserted, {result['updated']} updated."})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@data_bp.route("/api/research/benchmark")
def api_research_benchmark():
    """Expose latest research benchmark leaderboard for dashboard consumption."""
    explicit = request.args.get("path", "").strip()
    candidates = []
    if explicit:
        candidates.append((ROOT / explicit).resolve())
    candidates.append((ROOT / "results" / "research_benchmark" / "leaderboard.json").resolve())

    for cand in candidates:
        try:
            if cand.exists() and cand.is_file() and str(cand).startswith(str(ROOT.resolve())):
                payload = json.loads(cand.read_text("utf-8"))
                payload["_source"] = str(cand.relative_to(ROOT).as_posix())
                return jsonify(payload)
        except Exception:
            continue

    # Fallback: pick most recently modified leaderboard under results/
    try:
        all_reports = list((ROOT / "results").rglob("leaderboard.json"))
        all_reports = [p.resolve() for p in all_reports if p.is_file() and str(p.resolve()).startswith(str(ROOT.resolve()))]
        if all_reports:
            latest = max(all_reports, key=lambda p: p.stat().st_mtime)
            payload = json.loads(latest.read_text("utf-8"))
            payload["_source"] = str(latest.relative_to(ROOT).as_posix())
            return jsonify(payload)
    except Exception:
        pass

    return jsonify({"error": "benchmark_not_found", "hint": "Run python -m src.scripts.run_research_benchmark first."}), 404


@data_bp.route("/media/<path:filepath>")
def serve_media(filepath: str):
    abs_path = (DATA / filepath).resolve()
    if not str(abs_path).startswith(str(DATA.resolve())):
        abort(403)
    if not abs_path.exists():
        abort(404)
    return send_file(str(abs_path))


@data_bp.route("/media_cloud")
def serve_media_cloud():
    uri = str(request.args.get("uri") or "").strip()
    if not uri or not is_s3_uri(uri):
        abort(400)
    try:
        local_path = _media_cloud_fetcher().ensure_local(uri)
    except Exception:
        abort(404)
    if not local_path.exists():
        abort(404)
    return send_file(str(local_path))
