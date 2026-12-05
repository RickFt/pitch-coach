from __future__ import annotations

import json
import math
import re
from pathlib import Path

from src.dashboard.live_jury import compact_live_jury_state


PERSONA_THRESHOLDS: dict[str, dict[str, float]] = {
    "investor_pitch": {
        "posture_min": 60.0,
        "eye_contact_min": 62.0,
        "gesture_min": 50.0,
        "engagement_min": 60.0,
    }
}


DIMENSION_ORDER: tuple[str, ...] = (
    "problem",
    "solution",
    "market",
    "traction",
    "business_model",
    "team",
    "ask",
    "unique_insight",
    "storytelling",
    "conciseness",
    "competitive_edge",
    "financial_clarity",
)


DEFAULT_INVESTOR_RUBRIC_SPEC: dict[str, dict[str, float]] = {
    "problem":           {"weight": 0.12, "min_score": 50.0},
    "solution":          {"weight": 0.12, "min_score": 50.0},
    "market":            {"weight": 0.09, "min_score": 45.0},
    "traction":          {"weight": 0.14, "min_score": 50.0},
    "business_model":    {"weight": 0.09, "min_score": 45.0},
    "team":              {"weight": 0.08, "min_score": 45.0},
    "ask":               {"weight": 0.09, "min_score": 50.0},
    "unique_insight":    {"weight": 0.05, "min_score": 40.0},
    "storytelling":      {"weight": 0.08, "min_score": 40.0},
    "conciseness":       {"weight": 0.07, "min_score": 40.0},
    "competitive_edge":  {"weight": 0.05, "min_score": 40.0},
    "financial_clarity": {"weight": 0.02, "min_score": 35.0},
}


DEFAULT_EXERCISE_LIBRARY: dict[str, list[dict[str, object]]] = {
    "problem": [
        {
            "difficulty": "hard",
            "estimated_minutes": 12,
            "objective": "Quantifier la douleur client avec precision.",
            "success_criteria": "Reponse avec un persona, une douleur et 1 metrique chiffre.",
            "exercise_set": [
                "En 45 secondes, decris le probleme avec qui souffre exactement.",
                "Ajoute un cout mesurable du probleme (temps, argent, taux de perte).",
                "Conclue avec pourquoi ce probleme est urgent maintenant.",
            ],
        },
        {
            "difficulty": "medium",
            "estimated_minutes": 8,
            "objective": "Rendre le probleme concret et verifiable.",
            "success_criteria": "Reponse avec 1 exemple client concret.",
            "exercise_set": [
                "Donne un exemple client reel en 3 phrases.",
                "Explique comment ce probleme impacte un KPI business.",
            ],
        },
    ],
    "solution": [
        {
            "difficulty": "hard",
            "estimated_minutes": 12,
            "objective": "Montrer en quoi la solution est 10x meilleure.",
            "success_criteria": "Comparaison claire avant/apres avec une metrique.",
            "exercise_set": [
                "Explique ton mecanisme produit en 3 etapes, sans jargon.",
                "Compare ton approche a une alternative existante avec un gain chiffre.",
                "Termine par la preuve que ce n'est pas juste une feature.",
            ],
        },
        {
            "difficulty": "medium",
            "estimated_minutes": 8,
            "objective": "Clarifier le lien probleme-solution.",
            "success_criteria": "Chaque affirmation produit renvoie au probleme cible.",
            "exercise_set": [
                "Reformule: probleme, solution, resultat attendu, en 30 secondes.",
                "Supprime toute phrase qui n'apporte pas de preuve.",
            ],
        },
    ],
    "market": [
        {
            "difficulty": "hard",
            "estimated_minutes": 10,
            "objective": "Structurer un TAM-SAM-SOM defendable.",
            "success_criteria": "3 couches marche avec hypotheses explicites.",
            "exercise_set": [
                "Annonce TAM, SAM, SOM dans cet ordre avec chiffres.",
                "Justifie chaque hypothese en une phrase.",
            ],
        }
    ],
    "traction": [
        {
            "difficulty": "hard",
            "estimated_minutes": 12,
            "objective": "Prouver la traction par des metriques coherentes.",
            "success_criteria": "3 metriques reliees (croissance, retention, revenu).",
            "exercise_set": [
                "Cite 3 metriques: volume, vitesse, qualite (ex: retention).",
                "Ajoute une tendance temporelle (hebdo ou mensuelle).",
                "Explique la prochaine etape traction attendue en 60 jours.",
            ],
        },
        {
            "difficulty": "medium",
            "estimated_minutes": 8,
            "objective": "Ancrer les chiffres dans une periode precise.",
            "success_criteria": "Chaque chiffre est date ou contextualise.",
            "exercise_set": [
                "Refais la reponse en ajoutant une date a chaque metrique.",
                "Remplace tout mot vague par une valeur concrete.",
            ],
        },
    ],
    "business_model": [
        {
            "difficulty": "medium",
            "estimated_minutes": 9,
            "objective": "Expliciter qui paie, combien, et avec quelle marge.",
            "success_criteria": "Prix, segment payeur, marge brute mentionnes.",
            "exercise_set": [
                "En 40 secondes: qui paie, combien, frequence de paiement.",
                "Ajoute une hypothese de marge brute realiste.",
            ],
        }
    ],
    "team": [
        {
            "difficulty": "medium",
            "estimated_minutes": 8,
            "objective": "Montrer l'avantage equipe de facon credibilisante.",
            "success_criteria": "Lien explicite entre profil equipe et execution.",
            "exercise_set": [
                "Associe chaque cofondateur a un risque execution qu'il reduit.",
                "Donne une preuve de vitesse d'execution de l'equipe.",
            ],
        }
    ],
    "ask": [
        {
            "difficulty": "hard",
            "estimated_minutes": 10,
            "objective": "Presenter un ask investissable et jalonne.",
            "success_criteria": "Montant, runway, et jalons 18 mois explicitement cites.",
            "exercise_set": [
                "Annonce le montant, le runway et 3 jalons mesurables.",
                "Justifie pourquoi ce montant est optimal.",
            ],
        },
        {
            "difficulty": "medium",
            "estimated_minutes": 7,
            "objective": "Rendre l'usage des fonds specifique.",
            "success_criteria": "Repartition budget par poste principale.",
            "exercise_set": [
                "Decoupe l'ask en 3 postes budgetaires.",
                "Associe chaque poste a un resultat attendu.",
            ],
        },
    ],
    "unique_insight": [
        {
            "difficulty": "medium",
            "estimated_minutes": 8,
            "objective": "Exprimer un insight non evident et defensif.",
            "success_criteria": "Insight relie a un avantage durable.",
            "exercise_set": [
                "Donne une verite contre-intuitive de ton marche.",
                "Explique pourquoi ton equipe peut l'exploiter mieux que les autres.",
            ],
        }
    ],
    "storytelling": [
        {
            "difficulty": "medium",
            "estimated_minutes": 10,
            "objective": "Ouvrir par une histoire percutante qui plante le probleme.",
            "success_criteria": "Les 30 premieres secondes creent une tension ou surprise.",
            "exercise_set": [
                "Raconte l'histoire d'un utilisateur reel qui souffre de ce probleme en 45 secondes.",
                "Commence par 'Imaginez…' ou 'Il y a 6 mois, X a perdu Y a cause de…'.",
                "Demande: quel detail de l'histoire rend l'ecoute impossible d'arreter?",
            ],
        },
        {
            "difficulty": "hard",
            "estimated_minutes": 12,
            "objective": "Construire un arc narratif complet sur l'ensemble du pitch.",
            "success_criteria": "Tension initiale → climax → resolution claire.",
            "exercise_set": [
                "Structure ton pitch en 3 actes: tension, tournant, resolution.",
                "Identifie ou est la 'promesse' de transformation dans ton pitch.",
                "Verifie que chaque section fait avancer la tension narrative.",
            ],
        },
    ],
    "conciseness": [
        {
            "difficulty": "hard",
            "estimated_minutes": 8,
            "objective": "Exprimer la proposition de valeur complete en 60 secondes maximum.",
            "success_criteria": "Pitch complet sans mot inutile ni repetition.",
            "exercise_set": [
                "Fais ton pitch en 60 secondes chrono — pas un mot de plus.",
                "Identifie et supprime 3 phrases redondantes ou vagues.",
                "Reformule chaque affirmation en une seule phrase active sans jargon.",
            ],
        },
        {
            "difficulty": "medium",
            "estimated_minutes": 6,
            "objective": "Tester la densite de signal de chaque phrase.",
            "success_criteria": "Aucune phrase ne peut etre supprimee sans perte d'information.",
            "exercise_set": [
                "Pour chaque phrase de ta reponse: est-elle indispensable?",
                "Reduis ta reponse de 30% sans perdre d'argument cle.",
            ],
        },
    ],
    "competitive_edge": [
        {
            "difficulty": "hard",
            "estimated_minutes": 10,
            "objective": "Articuler clairement votre avantage concurrentiel defensible.",
            "success_criteria": "Avantage lie a une barriere concrete (data, reseau, brevet, vitesse).",
            "exercise_set": [
                "Nomme 2 concurrents directs et explique en quoi tu es 5x meilleur sur 1 axe precis.",
                "Decris la barriere a l'entree que tu construis (donnees, effet reseau, marque).",
                "Justifie pourquoi cette barriere s'elargit avec le temps.",
            ],
        },
        {
            "difficulty": "medium",
            "estimated_minutes": 7,
            "objective": "Cartographier le paysage concurrentiel de facon credible.",
            "success_criteria": "Mention de 3 alternatives avec positionnement clair.",
            "exercise_set": [
                "En 40 secondes, cite 3 alternatives et pourquoi chacune est inferieure.",
                "Explique ce que font les utilisateurs aujourd'hui sans ta solution.",
            ],
        },
    ],
    "financial_clarity": [
        {
            "difficulty": "hard",
            "estimated_minutes": 12,
            "objective": "Presenter des metriques financieres cles avec precision.",
            "success_criteria": "CAC, LTV, marge brute et runway exprimes avec chiffres reels.",
            "exercise_set": [
                "Cite ton CAC, ton LTV et ton ratio LTV/CAC en moins de 30 secondes.",
                "Explique ton chemin vers la profitabilite en 3 etapes avec des dates.",
                "Justifie le montant leve par rapport a ton burn rate actuel.",
            ],
        },
        {
            "difficulty": "medium",
            "estimated_minutes": 8,
            "objective": "Ancrer les projections financieres dans des hypotheses claires.",
            "success_criteria": "Chaque projection est liee a une hypothese explicite.",
            "exercise_set": [
                "Presente ton MRR actuel et ta croissance MoM sur 3 mois.",
                "Donne tes hypotheses de croissance: quelle metrique driver ton revenu?",
            ],
        },
    ],
    "delivery": [
        {
            "difficulty": "medium",
            "estimated_minutes": 6,
            "objective": "Reduire les fillers et stabiliser le debit.",
            "success_criteria": "Reduction d'au moins 50% des fillers.",
            "exercise_set": [
                "Refais la reponse en marquant une pause avant chaque idee cle.",
                "Supprime euh/hum/donc/genre et garde des phrases courtes.",
            ],
        }
    ],
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json_asset(path: Path) -> dict | None:
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_rubric_spec(persona: str) -> dict[str, dict[str, float]]:
    persona_name = str(persona or "investor_pitch").strip() or "investor_pitch"
    rubric_path = _project_root() / "data" / "assets" / f"rubric_{persona_name}.json"
    payload = _load_json_asset(rubric_path) or {}
    dims = payload.get("dimensions") if isinstance(payload, dict) else None
    if isinstance(dims, dict) and dims:
        result: dict[str, dict[str, float]] = {}
        for dim in DIMENSION_ORDER:
            spec = dims.get(dim) or {}
            if not isinstance(spec, dict):
                continue
            weight = _safe_float(spec.get("weight"), 0.0)
            min_score = _safe_float(spec.get("min_score"), 45.0)
            if weight > 0.0:
                result[dim] = {"weight": weight, "min_score": min_score}
        if result:
            weight_sum = sum(v["weight"] for v in result.values())
            if weight_sum > 0.0:
                for dim in result:
                    result[dim]["weight"] = result[dim]["weight"] / weight_sum
                return result
    return dict(DEFAULT_INVESTOR_RUBRIC_SPEC)


def _load_exercise_library() -> dict[str, list[dict[str, object]]]:
    path = _project_root() / "data" / "assets" / "exercise_library.json"
    payload = _load_json_asset(path) or {}
    exercises = payload.get("exercises") if isinstance(payload, dict) else None
    if not isinstance(exercises, dict) or not exercises:
        return DEFAULT_EXERCISE_LIBRARY
    normalized: dict[str, list[dict[str, object]]] = {}
    for dim, items in exercises.items():
        if not isinstance(items, list):
            continue
        clean_items: list[dict[str, object]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            clean_items.append(item)
        if clean_items:
            normalized[str(dim)] = clean_items
    return normalized or DEFAULT_EXERCISE_LIBRARY


def _severity_bucket(score: float) -> str:
    if score < 35.0:
        return "hard"
    if score < 60.0:
        return "medium"
    return "light"


def _pick_exercise(
    library: dict[str, list[dict[str, object]]],
    dimension: str,
    score: float,
) -> dict[str, object]:
    bucket = _severity_bucket(score)
    candidates = list(library.get(dimension) or [])
    if not candidates and dimension != "delivery":
        candidates = list(library.get("delivery") or [])
    if not candidates:
        return {
            "difficulty": "medium",
            "estimated_minutes": 8,
            "objective": f"Ameliorer {dimension}.",
            "success_criteria": "Reponse plus claire et plus precise.",
            "exercise_set": [
                f"Reponds en 30s avec 1 chiffre sur '{dimension}'.",
                "Ajoute un exemple client concret.",
                "Conclue avec un impact business mesurable.",
            ],
        }

    exact = [item for item in candidates if str(item.get("difficulty") or "").strip() == bucket]
    if exact:
        return exact[0]
    return candidates[0]


def _compute_coherence_issues(dims: dict[str, float]) -> list[str]:
    issues: list[str] = []
    problem = _safe_float(dims.get("problem"), 0.0)
    solution = _safe_float(dims.get("solution"), 0.0)
    traction = _safe_float(dims.get("traction"), 0.0)
    market = _safe_float(dims.get("market"), 0.0)
    ask = _safe_float(dims.get("ask"), 0.0)

    if solution - problem >= 22.0:
        issues.append("solution_too_strong_vs_problem")
    if ask - traction >= 28.0:
        issues.append("ask_not_supported_by_traction")
    if market >= 70.0 and traction <= 35.0:
        issues.append("big_market_low_validation")

    return issues


def _parse_number_token(raw_value: str, raw_suffix: str) -> float:
    value = _safe_float(str(raw_value).replace(",", "."), 0.0)
    suffix = str(raw_suffix or "").strip().lower()
    multiplier = 1.0
    if suffix in {"k", "thousand"}:
        multiplier = 1_000.0
    elif suffix in {"m", "million"}:
        multiplier = 1_000_000.0
    elif suffix in {"b", "billion", "bn"}:
        multiplier = 1_000_000_000.0
    return value * multiplier


def _extract_turn_metric_claims(text: str) -> list[dict]:
    if not text:
        return []

    metric_patterns: dict[str, str] = {
        "clients": r"clients?|customers?",
        "users": r"users?|utilisateurs?",
        "revenue": r"arr|mrr|revenue|revenu|ca|chiffre d'affaires",
        "growth": r"growth|croissance",
        "retention": r"retention|r[eé]tention",
        "churn": r"churn",
        "runway": r"runway",
    }
    claims: list[dict] = []
    lower = str(text or "").lower()

    for metric, kw_pattern in metric_patterns.items():
        # Pattern A: metric then number, e.g. "ARR 1.2M".
        pattern_a = re.compile(
            rf"(?:{kw_pattern})[^\d%]{{0,24}}(\d+(?:[\.,]\d+)?)\s*(%|k|m|b|bn|million|billion|thousand)?",
            re.IGNORECASE,
        )
        for m in pattern_a.finditer(lower):
            raw_num = str(m.group(1) or "")
            raw_suffix = str(m.group(2) or "")
            value = _parse_number_token(raw_num, raw_suffix)
            if value <= 0:
                continue
            claims.append(
                {
                    "metric": metric,
                    "value": round(value, 3),
                    "suffix": raw_suffix.lower(),
                    "raw": m.group(0),
                }
            )

        # Pattern B: number then metric, e.g. "120 clients".
        pattern_b = re.compile(
            rf"(\d+(?:[\.,]\d+)?)\s*(%|k|m|b|bn|million|billion|thousand)?[^\w]{{0,6}}(?:{kw_pattern})",
            re.IGNORECASE,
        )
        for m in pattern_b.finditer(lower):
            raw_num = str(m.group(1) or "")
            raw_suffix = str(m.group(2) or "")
            value = _parse_number_token(raw_num, raw_suffix)
            if value <= 0:
                continue
            claims.append(
                {
                    "metric": metric,
                    "value": round(value, 3),
                    "suffix": raw_suffix.lower(),
                    "raw": m.group(0),
                }
            )

    return claims


def _values_conflict(v1: float, v2: float, rel_gap_threshold: float = 0.35) -> bool:
    hi = max(v1, v2)
    lo = max(1e-9, min(v1, v2))
    rel_gap = (hi - lo) / lo
    return rel_gap >= rel_gap_threshold


def _detect_claim_contradictions(turns: list[dict]) -> dict:
    if not turns:
        return {"pass": True, "issues": [], "claim_count": 0}

    by_metric: dict[str, list[dict]] = {}
    claim_count = 0
    for idx, turn in enumerate(turns, start=1):
        transcript = str(turn.get("transcript") or "").strip()
        claims = _extract_turn_metric_claims(transcript)
        for claim in claims:
            claim_count += 1
            metric = str(claim.get("metric") or "unknown")
            by_metric.setdefault(metric, []).append(
                {
                    "turn_index": idx,
                    "value": _safe_float(claim.get("value"), 0.0),
                    "suffix": str(claim.get("suffix") or ""),
                    "raw": str(claim.get("raw") or ""),
                }
            )

    issues: list[dict] = []
    for metric, entries in by_metric.items():
        if len(entries) < 2:
            continue
        values = [float(e.get("value") or 0.0) for e in entries if _safe_float(e.get("value"), 0.0) > 0.0]
        if len(values) < 2:
            continue
        min_v = min(values)
        max_v = max(values)
        if _values_conflict(min_v, max_v):
            issues.append(
                {
                    "metric": metric,
                    "min_value": round(min_v, 3),
                    "max_value": round(max_v, 3),
                    "evidence": entries[:4],
                }
            )

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "claim_count": claim_count,
    }


# Maps jury target to human-readable ready label
_TARGET_READY_LABELS: dict[str, str] = {
    "investor":    "investor_ready",
    "yc":          "yc_ready",
    "hec":         "hec_ready",
    "station_f":   "stationf_ready",
    "vc_series_a": "series_a_ready",
    "angel":       "angel_ready",
    "corporate":   "corporate_ready",
}


def _build_exam_verdict(
    dims: dict[str, float],
    substance_score: float,
    transcript_stats: dict,
    rubric_spec: dict[str, dict[str, float]],
    claim_consistency: dict | None = None,
    target: str = "investor",
) -> dict:
    total_words = int(_safe_float((transcript_stats or {}).get("total_words"), 0.0))
    filler_pct = _safe_float((transcript_stats or {}).get("filler_ratio_pct"), 0.0)

    weighted = 0.0
    active_weight = 0.0
    floor_failures: list[str] = []
    for dim, spec in rubric_spec.items():
        value = _safe_float(dims.get(dim), 0.0)
        weight = _safe_float(spec.get("weight"), 0.0)
        min_score = _safe_float(spec.get("min_score"), 45.0)
        if value < min_score:
            floor_failures.append(dim)
        weighted += value * weight
        active_weight += weight
    rubric_weighted = round(weighted / active_weight, 1) if active_weight > 0 else round(_safe_float(substance_score), 1)

    coherence_issues = _compute_coherence_issues(dims)
    claim_consistency_payload = claim_consistency or {"pass": True, "issues": [], "claim_count": 0}
    gates = {
        "min_words": {
            "value": total_words,
            "target": 45,
            "pass": total_words >= 45,
        },
        "filler_ratio": {
            "value": round(filler_pct, 1),
            "target_max": 8.0,
            "pass": filler_pct <= 8.0,
        },
        "dimension_floors": {
            "failed_dimensions": floor_failures,
            "pass": len(floor_failures) == 0,
        },
        "coherence": {
            "issues": coherence_issues,
            "pass": len(coherence_issues) == 0,
        },
        "claim_consistency": {
            "issues": list(claim_consistency_payload.get("issues") or []),
            "claim_count": int(_safe_float(claim_consistency_payload.get("claim_count"), 0.0)),
            "pass": bool(claim_consistency_payload.get("pass", True)),
        },
    }
    failed_gates = [name for name, data in gates.items() if not bool(data.get("pass"))]

    readiness_score = rubric_weighted
    if failed_gates:
        readiness_score = round(max(0.0, readiness_score - 8.0 * len(failed_gates)), 1)

    ready_label = _TARGET_READY_LABELS.get(str(target or "investor").lower()) or "investor_ready"
    if readiness_score >= 78.0 and not failed_gates:
        label = ready_label
    elif readiness_score >= 62.0:
        label = "practice_ready"
    else:
        label = "not_ready"

    rationale: list[str] = []
    if floor_failures:
        rationale.append(f"Dimensions sous le seuil: {', '.join(floor_failures)}")
    if coherence_issues:
        rationale.append(f"Problemes de coherence detectes: {', '.join(coherence_issues)}")
    claim_issues = list(claim_consistency_payload.get("issues") or [])
    if claim_issues:
        metric_names = [str(x.get("metric") or "metric") for x in claim_issues]
        rationale.append(f"Contradictions de claims detectees: {', '.join(metric_names)}")
    if total_words < 45:
        rationale.append("Reponses trop courtes pour une evaluation investisseur fiable.")
    if filler_pct > 8.0:
        rationale.append("Debit trop charge en fillers, impact sur la credibilite.")
    if not rationale:
        rationale.append("Signal global coherent sur contenu et execution.")

    return {
        "label": label,
        "readiness_score": readiness_score,
        "rubric_weighted_score": rubric_weighted,
        "gates": gates,
        "failed_gates": failed_gates,
        "rationale": rationale,
    }


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _trend_label(delta: float, epsilon: float = 2.0) -> str:
    if delta >= epsilon:
        return "improved"
    if delta <= -epsilon:
        return "regressed"
    return "stable"


def _dimension_turn_dict(turn: dict) -> dict[str, float]:
    analysis = turn.get("analysis") or {}
    dimensions = analysis.get("dimensions") or {}
    return {str(k): _safe_float(v) for k, v in dimensions.items()}


def compute_dimension_progression(turns: list[dict]) -> dict[str, dict]:
    if not turns:
        return {}

    first = _dimension_turn_dict(turns[0])
    last = _dimension_turn_dict(turns[-1])
    keys = sorted(set(first.keys()) | set(last.keys()))

    progression: dict[str, dict] = {}
    for key in keys:
        baseline = _safe_float(first.get(key), 0.0)
        latest = _safe_float(last.get(key), baseline)
        delta = round(latest - baseline, 1)
        progression[key] = {
            "baseline": round(baseline, 1),
            "latest": round(latest, 1),
            "delta": delta,
            "trend": _trend_label(delta),
        }
    return progression


def compute_transcript_stats(turns: list[dict], fallback_text: str | None = None) -> dict:
    text = " ".join(str((t.get("transcript") or "")).strip() for t in turns).strip()
    if not text and fallback_text:
        text = str(fallback_text).strip()
    words = re.findall(r"\b\w+\b", text.lower())
    total_words = len(words)
    unique_words = len(set(words))
    filler_tokens = {"euh", "hum", "ben", "donc", "genre", "voila", "voilà", "uh", "um"}
    fillers = sum(1 for w in words if w in filler_tokens)
    turn_count = len(turns) if turns else (1 if text else 0)
    avg_words = round(total_words / max(1, turn_count), 1)
    diversity = round((unique_words / total_words) * 100.0, 1) if total_words else 0.0
    filler_ratio = round((fillers / total_words) * 100.0, 1) if total_words else 0.0

    return {
        "turn_count": turn_count,
        "total_words": total_words,
        "avg_words_per_turn": avg_words,
        "lexical_diversity_pct": diversity,
        "filler_ratio_pct": filler_ratio,
        "filler_count": fillers,
    }


def combined_session_transcript(session: dict) -> str:
    turns = list(session.get("turns") or [])
    parts = [str((t.get("transcript") or "")).strip() for t in turns if str((t.get("transcript") or "")).strip()]
    if parts:
        return " ".join(parts).strip()
    stream = session.get("live_stream") or {}
    for key in ("last_final_transcript", "cumulative_transcript", "latest_transcript"):
        text = str(stream.get(key) or "").strip()
        if text:
            return text
    return str(session.get("fallback_transcript") or "").strip()


def _narrative_dimension_floor(text: str) -> dict[str, float]:
    """FR/EN product-narrative floor when keyword scorers under-credit a clear pitch."""
    from src.domain.grounded_rebound import extract_metrics

    folded = text.lower()
    words = re.findall(r"\b\w+\b", folded)
    metrics = extract_metrics(text)
    base = min(68.0, 30.0 + len(set(words)) * 0.28 + len(metrics) * 5.0)

    def hit(*keys: str) -> bool:
        return any(k in folded for k in keys)

    return {
        "problem": base + (12 if hit("problème", "probleme", "salaire", "stage", "pain", "douleur", "pas adaptée", "pas adaptee") else 0),
        "solution": base + (14 if hit("plateforme", "glassdoor", "tripadvisor", "noter", "solution", "produit", "app") else 0),
        "market": base + (10 if hit("marché", "marche", "français", "francais", "france", "étudiants", "etudiants", "tam", "sam") else -4),
        "traction": base + (8 if hit("utilisateurs", "clients", "pilotes", "traction", "mrr", "arr") else -14) + (6 if metrics else 0),
        "business_model": base + (12 if hit("monétis", "monetis", "pub", "revenu", "pricing", "paie", "abonnement", "publicité", "publicite") else -6),
        "team": base + (6 if hit("équipe", "equipe", "fondateur", "team") else -16),
        "ask": base + (8 if hit("lev", "seed", "million", "runway", "financement") else -18),
        "unique_insight": base + (10 if hit("glassdoor", "pourquoi", "différence", "difference", "contre") else -8),
    }


def _analyze_transcript_content(transcript: str, language: str = "fr") -> tuple[dict, dict]:
    """Return (content_payload, feedback_dict) with graceful heuristic fallback."""
    text = str(transcript or "").strip()
    lang = "en" if str(language or "fr").lower().startswith("en") else "fr"
    if not text:
        empty_fb = (
            {
                "critical_points": ["No analyzable speech."],
                "concrete_advice": ["Retry a turn and speak more clearly into the mic."],
                "highlights": [],
            }
            if lang == "en"
            else {
                "critical_points": ["Aucun discours analysable."],
                "concrete_advice": ["Refais un tour en parlant plus clairement au micro."],
                "highlights": [],
            }
        )
        return {
            "substance_score": 0.0,
            "dimensions": {k: 0.0 for k in DIMENSION_ORDER[:8]},
            "evidence": {},
        }, empty_fb

    from src.domain.grounded_rebound import build_grounded_rebound, extract_metrics

    grounded = build_grounded_rebound(text, language=lang)
    metrics = extract_metrics(text)
    floor = _narrative_dimension_floor(text)
    dims = {k: float(v) for k, v in floor.items()}
    if lang == "en":
        highlight = (
            [f"Clear narrative: “{grounded.claims[0][:110]}”"] if grounded.claims
            else ["Understandable product intent"]
        )
    else:
        highlight = (
            [f"Narration claire: « {grounded.claims[0][:110]} »"] if grounded.claims
            else ["Message compréhensible"]
        )
    feedback = {
        "critical_points": grounded.critical_points or [grounded.critique],
        "concrete_advice": grounded.advice,
        "highlights": highlight,
    }

    try:
        from src.scripts.populate_raw_from_youtube import _content_analysis, _llm_feedback_fallback

        content = _content_analysis(text)
        llm_fb = _llm_feedback_fallback(text, content) or {}
        scored = {
            "problem": float(content.problem),
            "solution": float(content.solution),
            "market": float(content.market),
            "traction": float(content.traction),
            "business_model": float(content.business_model),
            "team": float(content.team),
            "ask": float(content.ask),
            "unique_insight": float(content.unique_insight),
        }
        # Take the max vs narrative floor so coherent product pitches aren't crushed
        # by keyword banks that under-score FR/EN niche vocabulary.
        dims = {k: round(min(100.0, max(scored.get(k, 0.0), floor.get(k, 0.0))), 1) for k in floor}
        # Keep French scorer copy only when the session language is French.
        if lang == "fr":
            if llm_fb.get("critical_points"):
                feedback["critical_points"] = list(llm_fb.get("critical_points") or [])[:3]
            if llm_fb.get("concrete_advice"):
                feedback["concrete_advice"] = list(llm_fb.get("concrete_advice") or [])[:3]
            if llm_fb.get("highlights"):
                feedback["highlights"] = list(llm_fb.get("highlights") or [])[:3]
        evidence = dict(getattr(content, "evidence", {}) or {})
    except Exception:
        dims = {k: round(min(100.0, max(0.0, v)), 1) for k, v in floor.items()}
        evidence = {}

    if metrics:
        evidence = {**(evidence or {}), "metrics": metrics}
    substance = round(sum(dims.values()) / max(1, len(dims)), 1)
    # Prefer grounded critique when scorer feedback is still generic (usually FR templates).
    generic_tokens = ("structure globale", "precision des chiffres", "précision des chiffres", "global structure")
    if any(any(tok in str(item).lower() for tok in generic_tokens) for item in feedback.get("critical_points") or []):
        feedback["critical_points"] = grounded.critical_points or [grounded.critique]
    if any(any(tok in str(item).lower() for tok in generic_tokens) for item in feedback.get("highlights") or []):
        feedback["highlights"] = highlight

    return (
        {"substance_score": substance, "dimensions": dims, "evidence": evidence},
        feedback,
    )


def ensure_session_analyzed(session: dict, transcript: str | None = None) -> dict:
    """If the session has speech but no scored turns, create one synthetic analyzed turn.

    This repairs the common live failure mode: audio/transcript captured in the UI,
    but finalize/summary runs with turn_count=0 (race, ASR delay, or server restart).
    """
    turns = list(session.get("turns") or [])
    text = str(transcript or "").strip() or combined_session_transcript(session)
    if text:
        session["fallback_transcript"] = text
    if turns:
        # Backfill missing analysis on the latest turn when possible.
        latest = turns[-1]
        analysis = latest.get("analysis") or {}
        if text and (not analysis.get("dimensions") or float(analysis.get("substance_score") or 0) <= 0):
            session_lang = str(session.get("language") or "fr")
            payload, feedback = _analyze_transcript_content(text, language=session_lang)
            analysis = {**analysis, **payload}
            latest["analysis"] = analysis
            latest.setdefault("transcript", text)
            rebound = latest.get("coach_rebound") or {}
            if not rebound.get("critique"):
                from src.domain.grounded_rebound import build_grounded_rebound

                grounded = build_grounded_rebound(
                    text,
                    dimensions=payload.get("dimensions") or {},
                    language=session_lang,
                    fallback_feedback=feedback,
                )
                latest["coach_rebound"] = {**(rebound or {}), **grounded.as_dict()}
            session["turns"] = turns
        return session

    if not text:
        return session

    session_lang = str(session.get("language") or "fr")
    payload, feedback = _analyze_transcript_content(text, language=session_lang)
    from src.domain.grounded_rebound import build_grounded_rebound

    grounded = build_grounded_rebound(
        text,
        dimensions=payload.get("dimensions") or {},
        language=session_lang,
        fallback_feedback=feedback,
    )
    session["turns"] = [
        {
            "turn_index": 1,
            "turn_kind": "qa",
            "transcript": text,
            "raw_transcript": text,
            "analysis": payload,
            "coach_rebound": grounded.as_dict(),
            "ts": int(__import__("time").time()),
            "synthetic": True,
        }
    ]
    session["next_question"] = grounded.next_question
    return session


def build_grounded_written_feedback(transcript: str, dimensions: dict[str, float], language: str = "fr") -> dict:
    from src.domain.grounded_rebound import build_grounded_rebound

    grounded = build_grounded_rebound(
        transcript,
        dimensions=dimensions,
        language=language,
    )
    ranked = sorted(
        ((str(k), float(v or 0.0)) for k, v in (dimensions or {}).items()),
        key=lambda item: item[1],
    )
    lang = "en" if str(language or "fr").lower().startswith("en") else "fr"
    if lang == "en":
        weak_labels = {
            "problem": "quantified customer pain",
            "solution": "differentiating mechanism",
            "market": "bottom-up market",
            "traction": "adoption proof",
            "business_model": "unit economics",
            "team": "team unfair advantage",
            "ask": "ask (amount + milestones)",
            "unique_insight": "unique insight",
        }
        strengths = []
        if grounded.claims:
            strengths.append(f"Clear narrative: “{grounded.claims[0][:110]}”")
        if grounded.metrics:
            strengths.append(f"Quantified anchor detected ({', '.join(grounded.metrics[:3])})")
        for dim, score in ranked[::-1]:
            if score >= 60:
                strengths.append(f"{weak_labels.get(dim, dim)} looks solid ({score:.0f}/100)")
            if len(strengths) >= 3:
                break
        if not strengths:
            strengths = ["Understandable product intent"]
        attention = [grounded.critique] if grounded.critique else []
        for dim, score in ranked:
            if score < 55:
                attention.append(f"Strengthen {weak_labels.get(dim, dim)} ({score:.0f}/100)")
            if len(attention) >= 3:
                break
        next_focus = list(grounded.advice[:1])
        for dim, score in ranked[:3]:
            if score < 60:
                next_focus.append(f"Prepare a 20s answer on {weak_labels.get(dim, dim)}")
            if len(next_focus) >= 3:
                break
    else:
        weak_labels = {
            "problem": "problème client chiffré",
            "solution": "mécanisme différenciant",
            "market": "marché bottom-up",
            "traction": "preuve d'adoption",
            "business_model": "unité économique",
            "team": "unfair advantage équipe",
            "ask": "ask (montant + jalons)",
            "unique_insight": "insight unique",
        }
        strengths = []
        if grounded.claims:
            strengths.append(f"Narration claire: « {grounded.claims[0][:110]} »")
        if grounded.metrics:
            strengths.append(f"Ancrage chiffré détecté ({', '.join(grounded.metrics[:3])})")
        for dim, score in ranked[::-1]:
            if score >= 60:
                strengths.append(f"{weak_labels.get(dim, dim)} plutôt solide ({score:.0f}/100)")
            if len(strengths) >= 3:
                break
        if not strengths:
            strengths = ["Intention de produit compréhensible"]
        attention = [grounded.critique] if grounded.critique else []
        for dim, score in ranked:
            if score < 55:
                attention.append(f"Renforcer {weak_labels.get(dim, dim)} ({score:.0f}/100)")
            if len(attention) >= 3:
                break
        next_focus = list(grounded.advice[:1])
        for dim, score in ranked[:3]:
            if score < 60:
                next_focus.append(f"Préparer une réponse 20s sur {weak_labels.get(dim, dim)}")
            if len(next_focus) >= 3:
                break
    while len(next_focus) < 3:
        next_focus.append(grounded.next_question)
        break

    return {
        "strengths": strengths[:3],
        "attention_points": attention[:3],
        "next_focus": next_focus[:3],
    }


def _stddev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return math.sqrt(var)


def analyze_nonverbal_video(video_path: Path) -> dict:
    """Analyze nonverbal cues; prefer MediaPipe stack, fallback to OpenCV proxy."""
    mp_payload = _analyze_nonverbal_mediapipe(video_path)
    if mp_payload is not None:
        return mp_payload

    return _analyze_nonverbal_opencv_proxy(video_path)


def _analyze_nonverbal_mediapipe(video_path: Path) -> dict | None:
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
    except Exception:
        return None

    # mp.solutions was removed in mediapipe >= 0.10.x
    if not hasattr(mp, "solutions"):
        return None

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None

        pose = mp.solutions.pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

        sampled = 0
        max_samples = 120
        frame_idx = 0
        shoulder_tilt_values: list[float] = []
        gaze_center_values: list[float] = []
        mouth_motion_values: list[float] = []
        prev_mouth_y: float | None = None

        while sampled < max_samples:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % 2 != 0:
                continue

            sampled += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            pose_result = pose.process(rgb)
            if pose_result.pose_landmarks:
                landmarks = pose_result.pose_landmarks.landmark
                left_sh = landmarks[11]
                right_sh = landmarks[12]
                shoulder_tilt_values.append(abs(float(left_sh.y) - float(right_sh.y)))

            face_result = face_mesh.process(rgb)
            if face_result.multi_face_landmarks:
                lm = face_result.multi_face_landmarks[0].landmark
                nose_x = float(lm[1].x)
                gaze_center_values.append(abs(nose_x - 0.5))
                upper_lip_y = float(lm[13].y)
                lower_lip_y = float(lm[14].y)
                mouth_gap = abs(lower_lip_y - upper_lip_y)
                if prev_mouth_y is not None:
                    mouth_motion_values.append(abs(mouth_gap - prev_mouth_y))
                prev_mouth_y = mouth_gap

        cap.release()
        pose.close()
        face_mesh.close()

        if sampled == 0:
            return None

        shoulder_tilt = float(np.mean(shoulder_tilt_values)) if shoulder_tilt_values else 0.08
        gaze_center = float(np.mean(gaze_center_values)) if gaze_center_values else 0.18
        mouth_motion = float(np.mean(mouth_motion_values)) if mouth_motion_values else 0.012

        posture_score = _clamp(100.0 - shoulder_tilt * 900.0)
        eye_contact_score = _clamp(100.0 - gaze_center * 260.0)
        gesture_score = _clamp(35.0 + mouth_motion * 2800.0)
        engagement_score = _clamp(0.4 * eye_contact_score + 0.35 * posture_score + 0.25 * gesture_score)

        return {
            "source": "mediapipe_pose_face_v1",
            "posture_score": round(posture_score, 1),
            "eye_contact_score": round(eye_contact_score, 1),
            "gesture_score": round(gesture_score, 1),
            "engagement_score": round(engagement_score, 1),
            "frame_sampled": sampled,
            "notes": [],
        }
    except Exception:
        return None


def _analyze_nonverbal_opencv_proxy(video_path: Path) -> dict:
    """Lightweight fallback nonverbal proxy from video."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return {
            "source": "unavailable",
            "posture_score": 50.0,
            "eye_contact_score": 50.0,
            "gesture_score": 50.0,
            "engagement_score": 50.0,
            "frame_sampled": 0,
            "notes": ["cv2 not available"],
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        # Audio-only files (mp3, wav, ogg) can't be opened as video — return None so
        # callers display "unavailable" rather than fake placeholder scores.
        return None

    cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))

    frame_idx = 0
    sampled = 0
    max_samples = 90
    prev_gray = None
    face_centers_x: list[float] = []
    face_centers_y: list[float] = []
    motion_acc = 0.0

    while sampled < max_samples:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % 3 != 0:
            continue

        sampled += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            cx = (x + fw / 2.0) / max(1.0, float(w))
            cy = (y + fh / 2.0) / max(1.0, float(h))
            face_centers_x.append(float(cx))
            face_centers_y.append(float(cy))

        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            motion_acc += float(np.mean(diff))
        prev_gray = gray

    cap.release()

    motion_mean = motion_acc / max(1, sampled - 1)
    motion_norm = _clamp((motion_mean / 24.0) * 100.0)

    if face_centers_x:
        mean_x = sum(face_centers_x) / len(face_centers_x)
        center_bias = abs(mean_x - 0.5)
        eye_contact = _clamp(100.0 - center_bias * 220.0)
        stability = _clamp(100.0 - (_stddev(face_centers_x) + _stddev(face_centers_y)) * 230.0)
    else:
        eye_contact = 45.0
        stability = 45.0

    gesture = _clamp(35.0 + motion_norm * 0.65)
    engagement = _clamp(0.4 * eye_contact + 0.35 * stability + 0.25 * gesture)

    notes: list[str] = []
    if not face_centers_x:
        notes.append("face not reliably detected")

    return {
        "source": "video_proxy_v1",
        "posture_score": round(stability, 1),
        "eye_contact_score": round(eye_contact, 1),
        "gesture_score": round(gesture, 1),
        "engagement_score": round(engagement, 1),
        "frame_sampled": sampled,
        "notes": notes,
    }


def _collect_nonverbal_scores(turns: list[dict], key: str) -> list[float]:
    values: list[float] = []
    for turn in turns:
        analysis = turn.get("analysis") or {}
        nonverbal = analysis.get("nonverbal") or {}
        if key in nonverbal:
            values.append(_safe_float(nonverbal.get(key), 0.0))
    return values


def compute_nonverbal_summary(turns: list[dict]) -> dict:
    posture = _collect_nonverbal_scores(turns, "posture_score")
    eye = _collect_nonverbal_scores(turns, "eye_contact_score")
    gesture = _collect_nonverbal_scores(turns, "gesture_score")

    def _series_payload(series: list[float]) -> dict:
        if not series:
            return {"avg": None, "delta": None, "trend": "unknown"}
        avg = round(sum(series) / len(series), 1)
        delta = round(series[-1] - series[0], 1)
        return {"avg": avg, "delta": delta, "trend": _trend_label(delta)}

    return {
        "posture": _series_payload(posture),
        "eye_contact": _series_payload(eye),
        "gesture": _series_payload(gesture),
    }


def evaluate_nonverbal_thresholds(nonverbal_summary: dict, persona: str) -> dict:
    thresholds = PERSONA_THRESHOLDS.get(persona) or PERSONA_THRESHOLDS["investor_pitch"]

    posture_avg = nonverbal_summary.get("posture", {}).get("avg")
    eye_avg = nonverbal_summary.get("eye_contact", {}).get("avg")
    gesture_avg = nonverbal_summary.get("gesture", {}).get("avg")
    engagement_avg_values = [
        x
        for x in [
            posture_avg,
            eye_avg,
            gesture_avg,
        ]
        if x is not None
    ]
    engagement_avg = round(sum(engagement_avg_values) / len(engagement_avg_values), 1) if engagement_avg_values else None

    checks = {
        "posture": {
            "value": posture_avg,
            "min": thresholds["posture_min"],
            "pass": posture_avg is not None and posture_avg >= thresholds["posture_min"],
        },
        "eye_contact": {
            "value": eye_avg,
            "min": thresholds["eye_contact_min"],
            "pass": eye_avg is not None and eye_avg >= thresholds["eye_contact_min"],
        },
        "gesture": {
            "value": gesture_avg,
            "min": thresholds["gesture_min"],
            "pass": gesture_avg is not None and gesture_avg >= thresholds["gesture_min"],
        },
        "engagement": {
            "value": engagement_avg,
            "min": thresholds["engagement_min"],
            "pass": engagement_avg is not None and engagement_avg >= thresholds["engagement_min"],
        },
    }

    failed = [k for k, v in checks.items() if not v["pass"]]
    return {
        "persona": persona,
        "adaptive": False,
        "thresholds_used": {
            "posture_min": thresholds["posture_min"],
            "eye_contact_min": thresholds["eye_contact_min"],
            "gesture_min": thresholds["gesture_min"],
            "engagement_min": thresholds["engagement_min"],
        },
        "checks": checks,
        "failed": failed,
    }


def evaluate_nonverbal_thresholds_adaptive(
    nonverbal_summary: dict,
    persona: str,
    baseline: dict | None,
) -> dict:
    """Evaluate nonverbal checks with optional per-session baseline adaptation.

    The adaptation is intentionally bounded to avoid overfitting and gaming:
    - If baseline is lower than default: thresholds can decrease moderately.
    - If baseline is higher than default: thresholds can increase slightly.
    """
    base = PERSONA_THRESHOLDS.get(persona) or PERSONA_THRESHOLDS["investor_pitch"]
    adapted = dict(base)

    if baseline:
        def _adapt(default_min: float, baseline_value: float | None) -> float:
            if baseline_value is None:
                return default_min
            delta = float(baseline_value) - float(default_min)
            shift = max(-12.0, min(8.0, delta * 0.35))
            return round(max(35.0, min(90.0, default_min + shift)), 1)

        adapted["posture_min"] = _adapt(base["posture_min"], baseline.get("posture_score"))
        adapted["eye_contact_min"] = _adapt(base["eye_contact_min"], baseline.get("eye_contact_score"))
        adapted["gesture_min"] = _adapt(base["gesture_min"], baseline.get("gesture_score"))
        adapted["engagement_min"] = _adapt(base["engagement_min"], baseline.get("engagement_score"))

    posture_avg = nonverbal_summary.get("posture", {}).get("avg")
    eye_avg = nonverbal_summary.get("eye_contact", {}).get("avg")
    gesture_avg = nonverbal_summary.get("gesture", {}).get("avg")
    engagement_avg_values = [
        x
        for x in [
            posture_avg,
            eye_avg,
            gesture_avg,
        ]
        if x is not None
    ]
    engagement_avg = round(sum(engagement_avg_values) / len(engagement_avg_values), 1) if engagement_avg_values else None

    checks = {
        "posture": {
            "value": posture_avg,
            "min": adapted["posture_min"],
            "pass": posture_avg is not None and posture_avg >= adapted["posture_min"],
        },
        "eye_contact": {
            "value": eye_avg,
            "min": adapted["eye_contact_min"],
            "pass": eye_avg is not None and eye_avg >= adapted["eye_contact_min"],
        },
        "gesture": {
            "value": gesture_avg,
            "min": adapted["gesture_min"],
            "pass": gesture_avg is not None and gesture_avg >= adapted["gesture_min"],
        },
        "engagement": {
            "value": engagement_avg,
            "min": adapted["engagement_min"],
            "pass": engagement_avg is not None and engagement_avg >= adapted["engagement_min"],
        },
    }

    failed = [k for k, v in checks.items() if not v["pass"]]
    return {
        "persona": persona,
        "adaptive": bool(baseline),
        "baseline": baseline or {},
        "thresholds_default": {
            "posture_min": base["posture_min"],
            "eye_contact_min": base["eye_contact_min"],
            "gesture_min": base["gesture_min"],
            "engagement_min": base["engagement_min"],
        },
        "thresholds_used": {
            "posture_min": adapted["posture_min"],
            "eye_contact_min": adapted["eye_contact_min"],
            "gesture_min": adapted["gesture_min"],
            "engagement_min": adapted["engagement_min"],
        },
        "checks": checks,
        "failed": failed,
    }


def compute_dimension_consistency(turns: list[dict]) -> dict[str, dict]:
    """Compute per-YC-dimension variance and consistency grade across all turns."""
    if len(turns) < 2:
        return {}

    per_dim: dict[str, list[float]] = {}
    for turn in turns:
        for dim, val in _dimension_turn_dict(turn).items():
            per_dim.setdefault(dim, []).append(val)

    result: dict[str, dict] = {}
    for dim, values in per_dim.items():
        if len(values) < 2:
            continue
        mean = sum(values) / len(values)
        sd = _stddev(values)
        cv = round((sd / mean) * 100.0, 1) if mean > 0 else 0.0
        # Lower stddev → higher consistency grade
        grade = "A" if sd <= 4.0 else ("B" if sd <= 8.0 else ("C" if sd <= 14.0 else "D"))
        result[dim] = {
            "mean": round(mean, 1),
            "stddev": round(sd, 1),
            "cv_pct": cv,
            "sample_count": len(values),
            "consistency_grade": grade,
        }
    return result


def build_session_summary(session: dict) -> dict:
    ensure_session_analyzed(session)
    turns = list(session.get("turns") or [])
    persona = str(session.get("vertical") or "investor_pitch")
    transcript = combined_session_transcript(session)
    progression = compute_dimension_progression(turns)
    transcript_stats = compute_transcript_stats(turns, fallback_text=transcript)
    consistency = compute_dimension_consistency(turns)
    nonverbal = compute_nonverbal_summary(turns)
    nonverbal_baseline = session.get("nonverbal_baseline") or None
    nonverbal_thresholds = evaluate_nonverbal_thresholds_adaptive(nonverbal, persona, nonverbal_baseline)

    deltas = [v.get("delta", 0.0) for v in progression.values()]
    avg_delta = round(sum(deltas) / len(deltas), 1) if deltas else 0.0
    global_trend = _trend_label(avg_delta, epsilon=1.5)

    latest_analysis = (turns[-1].get("analysis") or {}) if turns else {}
    latest_dims = {
        str(k): _safe_float(v)
        for k, v in (latest_analysis.get("dimensions") or {}).items()
    }
    if not latest_dims and progression:
        latest_dims = {
            dim: _safe_float((data or {}).get("latest"), 0.0)
            for dim, data in progression.items()
        }
    latest_substance = _safe_float(latest_analysis.get("substance_score"), 0.0)
    if latest_substance <= 0 and latest_dims:
        latest_substance = round(sum(latest_dims.values()) / max(1, len(latest_dims)), 1)

    substance_timeline = [
        round(_safe_float((turn.get("analysis") or {}).get("substance_score"), 0.0), 1)
        for turn in turns
    ]
    qa_turn_count = sum(1 for turn in turns if str(turn.get("turn_kind") or "qa") == "qa")
    pitch_turn_count = sum(1 for turn in turns if str(turn.get("turn_kind") or "") == "pitch_live")

    if transcript and latest_dims:
        written_feedback = build_grounded_written_feedback(
            transcript,
            latest_dims,
            language=str(session.get("language") or "fr"),
        )
    else:
        improved = [k for k, v in progression.items() if v.get("trend") == "improved"]
        regressed = [k for k, v in progression.items() if v.get("trend") == "regressed"]
        written_feedback = {
            "strengths": improved[:3] or ["Intention de pitch compréhensible"],
            "attention_points": regressed[:3] or ["Ajouter des preuves chiffrées datées"],
            "next_focus": [
                "Rendre l'ask plus concret (montant, runway, jalons)",
                "Ajouter 1 preuve traction chiffrée par réponse",
                "Conclure chaque réponse avec impact business",
            ],
        }

    return {
        "session_id": session.get("session_id"),
        "user_id": session.get("user_id") or "anonymous",
        "sample_id": session.get("sample_id"),
        "vertical": persona,
        "turn_count": len(turns) or int(transcript_stats.get("turn_count") or 0),
        "progression": progression,
        "nonverbal": nonverbal,
        "nonverbal_baseline": nonverbal_baseline or {},
        "nonverbal_thresholds": nonverbal_thresholds,
        "transcript_stats": transcript_stats,
        "transcript": transcript,
        "latest_substance_score": round(latest_substance, 1),
        "avg_dimension_delta": avg_delta,
        "global_trend": global_trend,
        "written_feedback": written_feedback,
        "dimension_consistency": consistency,
        "substance_timeline": substance_timeline,
        "qa_turn_count": qa_turn_count,
        "pitch_turn_count": pitch_turn_count,
        "live_jury": compact_live_jury_state(session.get("live_jury")),
        "generated_at": int(__import__("time").time()),
    }


# ──────────────────── LSP-style diagnostics (lsp_runtime_pattern) ────────────


_DIM_EXPLANATIONS: dict[str, dict[str, str]] = {
    "problem": {
        "high": "Le problème est bien articulé avec des preuves concrètes et un impact chiffré.",
        "mid": "Le problème est identifié mais manque de preuves chiffrées ou d'exemples clients.",
        "low": "Le problème n'est pas clairement défini ou trop vague pour convaincre un investisseur.",
    },
    "solution": {
        "high": "La solution est clairement différenciée et l'avantage concurrentiel est démontré.",
        "mid": "La solution existe mais l'argument '10x meilleur' n'est pas encore convaincant.",
        "low": "La solution n'est pas distincte ou le lien avec le problème reste flou.",
    },
    "market": {
        "high": "TAM/SAM/SOM clairement articulés avec des hypothèses réalistes et chiffrées.",
        "mid": "Le marché est mentionné mais sans structuration TAM/SAM/SOM claire.",
        "low": "Aucune donnée de marché crédible. Le potentiel n'est pas défini.",
    },
    "traction": {
        "high": "Métriques de traction concrètes : croissance, rétention ou revenus récents.",
        "mid": "Quelques indicateurs de traction mentionnés mais sans tendance ni benchmark.",
        "low": "Pas de preuve d'adoption ou de validation marché.",
    },
    "business_model": {
        "high": "Modèle économique clair : qui paie, combien, à quelle marge.",
        "mid": "Le modèle est évoqué mais les marges ou mécaniques de revenus restent floues.",
        "low": "Pas de modèle économique articulé.",
    },
    "team": {
        "high": "L'équipe démontre une expertise unique et un track record pertinent.",
        "mid": "L'équipe est présentée mais sans preuve de supériorité ou d'unfair advantage.",
        "low": "Aucune information différenciante sur l'équipe.",
    },
    "ask": {
        "high": "Le montant demandé est précis avec des jalons clairs sur 18 mois.",
        "mid": "Un montant est mentionné mais les jalons ou l'utilisation des fonds restent vagues.",
        "low": "Pas de demande claire ou de plan d'utilisation des fonds.",
    },
    "unique_insight": {
        "high": "Un insight unique et non-évident qui justifie 'pourquoi maintenant et pourquoi vous'.",
        "mid": "Un angle intéressant mais pas encore suffisamment contre-intuitif ou défensif.",
        "low": "Aucun insight différenciant identifiable dans la réponse.",
    },
}


def _explain_dimension_score(dim: str, score: float) -> str:
    tier = "high" if score >= 70 else ("mid" if score >= 45 else "low")
    bank = _DIM_EXPLANATIONS.get(dim, {})
    if not bank:
        return f"Score {score:.0f}/100 sur '{dim}'."
    return bank[tier]


def build_turn_diagnostic(turn: dict, turn_index: int, _session: dict) -> dict:
    """Produce an LSP-style diagnostic object explaining a single turn's scoring."""
    analysis = turn.get("analysis") or {}
    dimensions = analysis.get("dimensions") or {}
    substance_score = _safe_float(analysis.get("substance_score"), 0.0)
    transcript = str(turn.get("transcript") or "")

    dim_diagnostics = []
    for dim, score in sorted(dimensions.items()):
        score_f = _safe_float(score, 0.0)
        severity = "info" if score_f >= 70 else ("warning" if score_f >= 45 else "error")
        dim_diagnostics.append({
            "dimension": dim,
            "score": round(score_f, 1),
            "severity": severity,
            "message": _explain_dimension_score(dim, score_f),
        })

    words = re.findall(r"\b\w+\b", transcript.lower())
    filler_tokens = {"euh", "hum", "ben", "donc", "genre", "voila"}
    filler_count = sum(1 for w in words if w in filler_tokens)
    word_count = len(words)

    speech_diagnostics = []
    if word_count < 30:
        speech_diagnostics.append({
            "severity": "warning",
            "message": (
                f"Réponse courte ({word_count} mots). "
                "Un investisseur attend au moins 30 mots de contenu substantiel."
            ),
        })
    if word_count > 0 and (filler_count / word_count) > 0.08:
        speech_diagnostics.append({
            "severity": "warning",
            "message": f"Taux de mots de remplissage élevé ({filler_count}/{word_count}). Travaille la fluidité.",
        })
    if substance_score < 40:
        speech_diagnostics.append({
            "severity": "error",
            "message": f"Score de substance faible ({substance_score:.0f}/100). La réponse manque de contenu factuel.",
        })
    elif substance_score >= 75:
        speech_diagnostics.append({
            "severity": "info",
            "message": f"Bon niveau de substance ({substance_score:.0f}/100).",
        })

    nonverbal = analysis.get("nonverbal") or {}
    nonverbal_diagnostics = []
    if nonverbal:
        posture = nonverbal.get("posture_score")
        eye = nonverbal.get("eye_contact_score")
        if posture is not None and _safe_float(posture) < 60:
            nonverbal_diagnostics.append({
                "severity": "warning",
                "message": f"Posture insuffisante ({posture:.0f}/100). Redresse-toi et stabilise tes épaules.",
            })
        if eye is not None and _safe_float(eye) < 62:
            nonverbal_diagnostics.append({
                "severity": "warning",
                "message": f"Contact visuel faible ({eye:.0f}/100). Regarde plus directement la caméra.",
            })

    all_diagnostics = dim_diagnostics + speech_diagnostics + nonverbal_diagnostics
    error_count = sum(1 for d in all_diagnostics if d["severity"] == "error")
    warning_count = sum(1 for d in all_diagnostics if d["severity"] == "warning")

    return {
        "turn_index": turn_index,
        "substance_score": round(substance_score, 1),
        "transcript_length": word_count,
        "diagnostics": all_diagnostics,
        "error_count": error_count,
        "warning_count": warning_count,
        "summary": f"{error_count} erreur(s), {warning_count} avertissement(s) sur ce tour.",
    }


def build_session_diagnostics(session: dict) -> dict:
    """Full LSP-style diagnostic report: per-turn explanations + session-wide consistency."""
    turns = list(session.get("turns") or [])
    consistency = compute_dimension_consistency(turns)

    turn_diagnostics = [
        build_turn_diagnostic(turn, i + 1, session)
        for i, turn in enumerate(turns)
    ]

    session_diagnostics = []
    for dim, c in consistency.items():
        if c["consistency_grade"] in ("C", "D"):
            session_diagnostics.append({
                "severity": "warning",
                "scope": "session",
                "dimension": dim,
                "message": (
                    f"Incohérence sur '{dim}': stddev={c['stddev']:.1f}, "
                    f"grade={c['consistency_grade']}. "
                    "Les scores varient fortement entre les tours — manque de maîtrise du sujet."
                ),
            })

    total_errors = sum(t["error_count"] for t in turn_diagnostics)
    total_warnings = sum(t["warning_count"] for t in turn_diagnostics)

    return {
        "session_id": session.get("session_id"),
        "user_id": session.get("user_id") or "anonymous",
        "turn_count": len(turns),
        "turn_diagnostics": turn_diagnostics,
        "session_diagnostics": session_diagnostics,
        "dimension_consistency": consistency,
        "total_errors": total_errors,
        "total_warnings": total_warnings,
        "generated_at": int(__import__("time").time()),
    }


def build_improvement_loop_payload(
    dimensions: dict[str, float],
    substance_score: float,
    transcript_stats: dict,
    persona: str = "investor_pitch",
    turns: list[dict] | None = None,
    target: str = "investor",
) -> dict:
    """Adaptive coaching plan used by analyze and session improvement endpoints."""
    dims = {str(k): _safe_float(v, 0.0) for k, v in (dimensions or {}).items()}
    ranked = sorted(dims.items(), key=lambda item: float(item[1] or 0.0))
    weakest = ranked[:3]

    rubric_spec = _load_rubric_spec(persona)
    exercise_library = _load_exercise_library()
    claim_consistency = _detect_claim_contradictions(list(turns or []))
    exam_verdict = _build_exam_verdict(
        dims,
        _safe_float(substance_score, 0.0),
        transcript_stats,
        rubric_spec,
        claim_consistency=claim_consistency,
        target=target,
    )

    impact_weights = {
        "problem": 1.35,
        "solution": 1.25,
        "market": 1.2,
        "traction": 1.15,
        "business_model": 1.15,
        "team": 1.0,
        "ask": 1.0,
        "unique_insight": 1.05,
    }

    weakness_ranking = []
    for dim, score in weakest:
        impact = float(impact_weights.get(dim, 1.0))
        severity = round((100.0 - float(score)) * impact, 1)
        rubric_floor = _safe_float((rubric_spec.get(dim) or {}).get("min_score"), 45.0)
        weakness_ranking.append(
            {
                "dimension": dim,
                "label": dim,
                "score": round(float(score), 1),
                "rubric_floor": rubric_floor,
                "rubric_gap": round(max(0.0, rubric_floor - float(score)), 1),
                "impact_weight": impact,
                "severity_index": severity,
            }
        )

    filler_pct = _safe_float((transcript_stats or {}).get("filler_ratio_pct"), 0.0)
    total_words = int(_safe_float((transcript_stats or {}).get("total_words"), 0.0))

    targeted_training = []
    for dim, score in weakest:
        exercise = _pick_exercise(exercise_library, dim, float(score))
        targeted_training.append(
            {
                "dimension": dim,
                "label": f"Booster {dim}",
                "difficulty": str(exercise.get("difficulty") or ("medium" if score >= 35 else "hard")),
                "estimated_minutes": int(_safe_float(exercise.get("estimated_minutes"), 8 if score >= 35 else 12)),
                "objective": str(exercise.get("objective") or f"Ameliorer {dim}."),
                "success_criteria": str(exercise.get("success_criteria") or "Reponse plus precise."),
                "exercise_set": list(exercise.get("exercise_set") or []),
            }
        )

    if filler_pct >= 8.0:
        delivery_exercise = _pick_exercise(exercise_library, "delivery", 30.0)
        targeted_training.append(
            {
                "dimension": "delivery",
                "label": "Fluidité orale",
                "difficulty": str(delivery_exercise.get("difficulty") or "medium"),
                "estimated_minutes": int(_safe_float(delivery_exercise.get("estimated_minutes"), 6)),
                "objective": str(delivery_exercise.get("objective") or "Stabiliser la delivery."),
                "success_criteria": str(delivery_exercise.get("success_criteria") or "Moins de fillers."),
                "exercise_set": list(delivery_exercise.get("exercise_set") or []),
            }
        )

    next_step = "Formule le problème avec qui souffre, combien ça coûte, et pourquoi maintenant."
    if weakest:
        weakest_dim = weakest[0][0]
        next_step = f"Priorité: remonter '{weakest_dim}' avec une réponse courte, chiffrée et vérifiable."
    if total_words < 45:
        next_step = "Allonge chaque réponse (45-90 mots) avec 1 preuve chiffrée et 1 exemple terrain."

    return {
        "overall_score": round(_safe_float(substance_score, 0.0), 1),
        "rubric_spec": rubric_spec,
        "claim_consistency": claim_consistency,
        "exam_verdict": exam_verdict,
        "weakness_ranking": weakness_ranking,
        "targeted_training": targeted_training,
        "loop": {
            "principle": "Boucle courte: diagnostiquer, corriger, re-tester sur la même dimension.",
            "stages": ["diagnose", "micro-drill", "retry", "compare"],
        },
        "next_step": next_step,
    }
