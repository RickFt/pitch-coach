"""
Ablation runner for Project X evaluation engine.

Tests 5 variants of the scoring pipeline on a fixed synthetic corpus:
  1. full        — full pipeline (calibration + MAD clip + shrinkage)
  2. no_mad      — skip MAD clip
  3. no_shrink   — skip Bayesian shrinkage
  4. raw_only    — skip model calibration entirely (raw input → weighted score)
  5. no_profile  — no profile-aware adjustment in heuristic model

Produces JSON + human-readable summary with MAE per criterion and overall.

Usage:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --out results/ablation_report.json
"""

import argparse
import json
import math
import random
import statistics
import sys
import os
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.evaluation_engine import EvaluationVertical, ScoringEngine

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
N_PER_VERTICAL = 120   # samples per vertical × language

# ─── Synthetic corpus generation ──────────────────────────────────────────────

VERTICALS = [
    EvaluationVertical.PITCH,
    EvaluationVertical.RECRUTEMENT,
    EvaluationVertical.SALES_TRAINING,
    EvaluationVertical.PRESENTATION,
]

PITCH_TRANSCRIPTS_FR = [
    "Notre solution adresse un marché de 4 milliards d'euros. Nous avons une traction de 120 clients payants. Notre moat est notre distribution exclusive via Bpifrance.",
    "Le problème que nous résolvons est critique: 70% des PME perdent des contrats faute de suivi. Notre outil automatise ce suivi avec un ROI mesurable en 30 jours.",
    "Nous avons un avantage compétitif unique: nos données propriétaires sur les comportements d'achat B2B en France. Pas de concurrent ne peut répliquer ça.",
    "Notre go-to-market est direct vers les directeurs commerciaux. Nous avons signé avec 3 grands comptes en pilote. La prochaine levée finance l'expansion Europe.",
]
PITCH_TRANSCRIPTS_EN = [
    "We address a $2B market with a proven GTM. Our traction is 200 paying customers at $500 ARR each. Our moat is network effect.",
    "The problem is clear: B2B sales cycles are 40% too long. Our AI cuts that by automating follow-up and objection handling in real time.",
    "We have a defensible differentiation: our proprietary dataset of 500K sales conversations that no competitor can replicate.",
    "Our ask is $1.5M seed round. We have 18 months runway and a clear path to Series A based on current ARR trajectory.",
]
RECRUTEMENT_TRANSCRIPTS = [
    "I led the migration of our payment infrastructure from monolith to microservices. I owned the technical decisions, stakeholder alignment, and delivery timeline.",
    "When I faced competing priorities, I structured the problem by impact and urgency. I delivered the highest-impact items first while communicating trade-offs clearly.",
    "My greatest learning was around stakeholder management at scale. I built a weekly sync with engineering, product, and ops to align on blockers proactively.",
]
SALES_TRANSCRIPTS = [
    "Your biggest risk right now is losing Q3 revenue because your team is chasing the wrong leads. Our solution targets that exact pain with measurable ROI in 60 days.",
    "I understand your objection about budget. Let me reframe: this is not a cost, it is a revenue recovery play. The payback period is under 4 months based on your own numbers.",
    "The decision maker I need is your VP Sales. The reason is that this is a revenue impact decision, not a tooling decision. Can we get 20 minutes with them this week?",
]
PRESENTATION_TRANSCRIPTS = [
    "The strategic risk we're discussing today is market timing. If we delay the launch by one quarter, we lose first-mover advantage in two key geographies.",
    "The three outcomes I want from this board session: approval of the $2M budget, alignment on the KPI framework, and nomination of an executive sponsor.",
    "Our execution plan is phased. Phase 1 delivers quick wins in 90 days. Phase 2 scales based on validated metrics. We never bet the company on phase 2 alone.",
]

TRANSCRIPTS_BY_VERTICAL = {
    EvaluationVertical.PITCH: PITCH_TRANSCRIPTS_FR + PITCH_TRANSCRIPTS_EN,
    EvaluationVertical.RECRUTEMENT: RECRUTEMENT_TRANSCRIPTS,
    EvaluationVertical.SALES_TRAINING: SALES_TRANSCRIPTS,
    EvaluationVertical.PRESENTATION: PRESENTATION_TRANSCRIPTS,
}

LANGUAGES = ["fr", "en"]
PROFILES_FR = [
    {"native_language": "fr", "target_language": "fr"},
    {"native_language": "fr", "target_language": "en"},
    None,
]
PROFILES_EN = [
    {"native_language": "en", "target_language": "en"},
    None,
]


def _generate_corpus(rng: random.Random) -> List[Dict]:
    """Build a fixed synthetic test corpus with ground-truth expert scores."""
    corpus = []
    for vertical in VERTICALS:
        criteria = ScoringEngine.get_criteria(vertical)
        keys = list(criteria.keys())
        transcripts = TRANSCRIPTS_BY_VERTICAL[vertical]

        for i in range(N_PER_VERTICAL):
            lang = LANGUAGES[i % 2]
            transcript = transcripts[i % len(transcripts)]
            duration = rng.randint(80, 300)

            # Ground-truth: draw from a realistic score distribution
            # Motivated by real annotation distributions — mean ~6.2, std ~1.5
            expert = {
                k: max(1.0, min(10.0, rng.gauss(6.2, 1.5)))
                for k in keys
            }

            # Raw observed scores: add observation noise (simulates ASR + rater variance)
            raw = {
                k: max(0.0, min(10.0, expert[k] + rng.gauss(0.0, 1.1)))
                for k in keys
            }

            profile = None
            if lang == "fr":
                profile = PROFILES_FR[i % len(PROFILES_FR)]
            else:
                profile = PROFILES_EN[i % len(PROFILES_EN)]

            context: Dict = {"language": lang, "expected_duration_seconds": 180}
            if profile:
                context["user_profile"] = profile

            corpus.append({
                "vertical": vertical,
                "transcript": transcript,
                "duration": duration,
                "raw_scores": raw,
                "expert_scores": expert,
                "context": context,
                "language": lang,
            })
    return corpus


# ─── Ablation variant runners ─────────────────────────────────────────────────

def _run_full(sample: Dict) -> Dict[str, float]:
    """Full pipeline: calibration + MAD clip + shrinkage + profile."""
    return ScoringEngine.predict_scores(
        vertical=sample["vertical"],
        raw_scores=sample["raw_scores"],
        transcript=sample["transcript"],
        duration_seconds=sample["duration"],
        context=sample["context"],
    )


def _run_no_mad(sample: Dict) -> Dict[str, float]:
    """Skip MAD outlier clipping."""
    raw = sample["raw_scores"]
    criteria = ScoringEngine.get_criteria(sample["vertical"])
    transcript = sample["transcript"]
    duration = sample["duration"]
    context = sample["context"]

    sanitized = ScoringEngine._sanitize_raw_scores(raw, criteria)
    payload = {"raw_scores": sanitized, "transcript": transcript,
               "duration_seconds": duration, "context": context}

    model = ScoringEngine.load_model(sample["vertical"])
    try:
        model_scores = ScoringEngine._extract_model_scores(model.predict(payload), criteria)
    except Exception:
        model_scores = {k: float(v) for k, v in sanitized.items()}

    quality = ScoringEngine._estimate_input_quality(transcript, duration, context=context)
    disagreement = ScoringEngine._estimate_model_disagreement(sanitized, model_scores)
    calibrated = ScoringEngine._calibrate_scores(sanitized, model_scores, quality, disagreement)

    # Shrinkage WITHOUT MAD clip
    shrinkage = min(0.55, max(0.05, ((1.0 - quality) * 0.45) + (0.08 * disagreement)))
    prior = 5.0
    stabilized = {}
    for k, v in calibrated.items():
        stabilized[k] = ScoringEngine.normalize_score((1.0 - shrinkage) * v + shrinkage * prior)
    return {k: ScoringEngine.normalize_score(stabilized.get(k, raw.get(k, 0.0))) for k in criteria}


def _run_no_shrink(sample: Dict) -> Dict[str, float]:
    """Skip Bayesian shrinkage (keep MAD clip, no prior pull)."""
    raw = sample["raw_scores"]
    criteria = ScoringEngine.get_criteria(sample["vertical"])
    transcript = sample["transcript"]
    duration = sample["duration"]
    context = sample["context"]

    sanitized = ScoringEngine._sanitize_raw_scores(raw, criteria)
    payload = {"raw_scores": sanitized, "transcript": transcript,
               "duration_seconds": duration, "context": context}

    model = ScoringEngine.load_model(sample["vertical"])
    try:
        model_scores = ScoringEngine._extract_model_scores(model.predict(payload), criteria)
    except Exception:
        model_scores = {k: float(v) for k, v in sanitized.items()}

    quality = ScoringEngine._estimate_input_quality(transcript, duration, context=context)
    disagreement = ScoringEngine._estimate_model_disagreement(sanitized, model_scores)
    calibrated = ScoringEngine._calibrate_scores(sanitized, model_scores, quality, disagreement)

    # MAD clip but NO shrinkage
    clipped = ScoringEngine._mad_clip(calibrated)
    return {k: ScoringEngine.normalize_score(clipped.get(k, 0.0)) for k in criteria}


def _run_raw_only(sample: Dict) -> Dict[str, float]:
    """Skip calibration entirely — return sanitized raw scores (no model blend)."""
    criteria = ScoringEngine.get_criteria(sample["vertical"])
    sanitized = ScoringEngine._sanitize_raw_scores(sample["raw_scores"], criteria)
    return {k: ScoringEngine.normalize_score(sanitized[k]) for k in criteria}


def _run_no_profile(sample: Dict) -> Dict[str, float]:
    """Full pipeline but strip user_profile from context (no fairness adjustment)."""
    ctx_stripped = {k: v for k, v in sample["context"].items() if k != "user_profile"}
    return ScoringEngine.predict_scores(
        vertical=sample["vertical"],
        raw_scores=sample["raw_scores"],
        transcript=sample["transcript"],
        duration_seconds=sample["duration"],
        context=ctx_stripped,
    )


VARIANTS = {
    "full": _run_full,
    "no_mad_clip": _run_no_mad,
    "no_shrinkage": _run_no_shrink,
    "raw_only": _run_raw_only,
    "no_profile_mod": _run_no_profile,
}

# ─── Metrics ──────────────────────────────────────────────────────────────────

def _mae(predicted: Dict[str, float], expert: Dict[str, float]) -> float:
    errors = [abs(predicted.get(k, 5.0) - expert[k]) for k in expert]
    return sum(errors) / len(errors) if errors else 0.0


def _weighted_mae(predicted: Dict[str, float], expert: Dict[str, float],
                  vertical: EvaluationVertical) -> float:
    """Weighted MAE using criterion weights defined in ScoringEngine."""
    criteria = ScoringEngine.get_criteria(vertical)
    total_w = 0.0
    wae = 0.0
    for k, crit in criteria.items():
        w = crit.weight
        wae += w * abs(predicted.get(k, 5.0) - expert.get(k, 5.0))
        total_w += w
    return wae / total_w if total_w > 0 else 0.0


def _pearson_r(preds: List[float], targets: List[float]) -> float:
    if len(preds) < 3:
        return float("nan")
    mean_p = sum(preds) / len(preds)
    mean_t = sum(targets) / len(targets)
    cov = sum((p - mean_p) * (t - mean_t) for p, t in zip(preds, targets)) / len(preds)
    std_p = math.sqrt(sum((p - mean_p) ** 2 for p in preds) / len(preds))
    std_t = math.sqrt(sum((t - mean_t) ** 2 for t in targets) / len(targets))
    if std_p < 1e-9 or std_t < 1e-9:
        return float("nan")
    return round(cov / (std_p * std_t), 4)


def _bootstrap_ci(values: List[float], n_boot: int = 1000, rng_seed: int = 42) -> Tuple[float, float]:
    """Bootstrap 95% CI for the mean of values."""
    rng = random.Random(rng_seed)
    boots = []
    n = len(values)
    for _ in range(n_boot):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return round(lo, 4), round(hi, 4)


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_ablation(out_path: str = None) -> Dict:
    rng = random.Random(SEED)
    corpus = _generate_corpus(rng)
    print(f"Generated corpus: {len(corpus)} samples across {len(VERTICALS)} verticals")

    results = {}

    for name, runner in VARIANTS.items():
        print(f"  Running variant: {name} ...", end=" ", flush=True)

        all_maes: List[float] = []
        all_preds: List[float] = []
        all_experts: List[float] = []

        per_vertical: Dict[str, List[float]] = {v.value: [] for v in VERTICALS}
        per_language: Dict[str, List[float]] = {"fr": [], "en": []}

        for sample in corpus:
            predicted = runner(sample)
            mae = _mae(predicted, sample["expert_scores"])
            all_maes.append(mae)

            # Flatten to compute Pearson r across composite
            pred_vals = [predicted.get(k, 5.0) for k in sample["expert_scores"]]
            exp_vals = list(sample["expert_scores"].values())
            all_preds.extend(pred_vals)
            all_experts.extend(exp_vals)

            per_vertical[sample["vertical"].value].append(mae)
            per_language[sample["language"]].append(mae)

        overall_mae = round(sum(all_maes) / len(all_maes), 4)
        ci_lo, ci_hi = _bootstrap_ci(all_maes)
        r = _pearson_r(all_preds, all_experts)

        results[name] = {
            "mae_overall": overall_mae,
            "mae_95ci": [ci_lo, ci_hi],
            "pearson_r": r,
            "mae_by_vertical": {
                v: round(sum(m) / len(m), 4) if m else None
                for v, m in per_vertical.items()
            },
            "mae_by_language": {
                lang: round(sum(m) / len(m), 4) if m else None
                for lang, m in per_language.items()
            },
        }
        delta = round(overall_mae - list(results.values())[0]["mae_overall"], 4) if name != "full" else 0.0
        print(f"MAE={overall_mae:.4f}  r={r:.4f}  Δ={'+' if delta>=0 else ''}{delta:.4f}")

    # Compute deltas vs full baseline
    baseline_mae = results["full"]["mae_overall"]
    baseline_r = results["full"]["pearson_r"]
    for name, r_dict in results.items():
        r_dict["delta_mae_vs_full"] = round(r_dict["mae_overall"] - baseline_mae, 4)
        r_dict["delta_r_vs_full"] = round(r_dict["pearson_r"] - baseline_r, 4)

    report = {
        "seed": SEED,
        "n_samples": len(corpus),
        "n_per_vertical": N_PER_VERTICAL,
        "verticals": [v.value for v in VERTICALS],
        "variants": results,
        "notes": (
            "Synthetic corpus with Gaussian expert scores (μ=6.2, σ=1.5) and "
            "observation noise (σ=1.1). Fixed seed=42 ensures reproducibility. "
            "MAE computed against expert scores per sample, averaged over all verticals and languages."
        ),
    }

    # Print summary table
    print("\n─── Ablation summary ───────────────────────────────────────")
    print(f"{'Variant':<20} {'MAE':>7} {'95CI':>18} {'r':>7} {'ΔMAE':>8}")
    print("─" * 65)
    for name, r_dict in results.items():
        lo, hi = r_dict["mae_95ci"]
        print(
            f"{name:<20} "
            f"{r_dict['mae_overall']:>7.4f} "
            f"[{lo:.4f}, {hi:.4f}]  "
            f"{r_dict['pearson_r']:>7.4f} "
            f"{r_dict['delta_mae_vs_full']:>+8.4f}"
        )
    print("─" * 65)

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nReport saved to {out_path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ablation study on Project X evaluation engine")
    parser.add_argument("--out", default="results/ablation_report.json",
                        help="Path to write JSON report")
    args = parser.parse_args()
    run_ablation(out_path=args.out)
