from __future__ import annotations

import json
import re
import time
from pathlib import Path

from src.dashboard.coach_live import build_improvement_loop_payload, build_session_summary
from src.dashboard.state import COACH_SESSIONS, DATA, ROOT
from src.domain.rubrics import get_weights as _rubric_weights_for_target


def _iter_saved_coach_summaries() -> list[dict]:
    out: list[dict] = []
    base = DATA / "assets" / "coach_sessions"
    if not base.exists():
        return out
    for path in base.glob("*/session_summary.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            payload["_path"] = str(path.relative_to(ROOT).as_posix())
            out.append(payload)
    return out


def _append_pipeline_trace(session: dict, name: str, status: str = "ok", **details) -> dict:
    trace = session.setdefault("pipeline_trace", [])
    event = {
        "sequence": len(trace),
        "name": name,
        "status": status,
        "ts": int(time.time()),
    }
    for key, value in details.items():
        if value is not None:
            event[key] = value
    trace.append(event)
    session["pipeline_trace"] = trace
    return event


def _build_profile_summary_from_sessions(user_id: str, sessions: list[dict]) -> dict:
    dimension_scores: dict[str, list[float]] = {}
    dimension_deltas: dict[str, list[float]] = {}
    nonverbal_scores: dict[str, list[float]] = {"posture": [], "eye_contact": [], "gesture": []}
    transcript_words: list[int] = []
    transcript_fillers: list[int] = []

    for session in sessions:
        progression = session.get("progression") or {}
        for dim, payload in progression.items():
            latest = payload.get("latest")
            delta = payload.get("delta")
            if latest is not None:
                dimension_scores.setdefault(dim, []).append(float(latest))
            if delta is not None:
                dimension_deltas.setdefault(dim, []).append(float(delta))

        nonverbal = session.get("nonverbal") or {}
        for key in nonverbal_scores:
            avg = (nonverbal.get(key) or {}).get("avg")
            if avg is not None:
                nonverbal_scores[key].append(float(avg))

        stats = session.get("transcript_stats") or {}
        word_count = stats.get("word_count")
        filler_count = stats.get("filler_count")
        if word_count is not None:
            transcript_words.append(int(word_count))
        if filler_count is not None:
            transcript_fillers.append(int(filler_count))

    weak_dimensions = sorted(
        (
            {
                "dimension": dim,
                "avg_latest": round(sum(values) / len(values), 1),
                "avg_delta": round(sum(dimension_deltas.get(dim, [0.0])) / max(len(dimension_deltas.get(dim, [0.0])), 1), 1),
                "sessions": len(values),
            }
            for dim, values in dimension_scores.items()
            if values
        ),
        key=lambda item: (item["avg_latest"], item["avg_delta"], item["dimension"]),
    )[:3]

    strong_dimensions = sorted(
        (
            {
                "dimension": dim,
                "avg_latest": round(sum(values) / len(values), 1),
                "sessions": len(values),
            }
            for dim, values in dimension_scores.items()
            if values
        ),
        key=lambda item: (-item["avg_latest"], item["dimension"]),
    )[:3]

    nonverbal_focus = sorted(
        (
            {
                "signal": key,
                "avg": round(sum(values) / len(values), 1),
            }
            for key, values in nonverbal_scores.items()
            if values
        ),
        key=lambda item: (item["avg"], item["signal"]),
    )

    coaching_priorities: list[str] = []
    for item in weak_dimensions:
        label = item["dimension"].replace("_", " ")
        if item["avg_delta"] < 0:
            coaching_priorities.append(f"Stabilise {label}: la tendance recule encore.")
        else:
            coaching_priorities.append(f"Renforce {label}: ce point reste sous le niveau attendu.")
    if nonverbal_focus and nonverbal_focus[0]["avg"] < 60:
        coaching_priorities.append(f"Travaille le non-verbal: {nonverbal_focus[0]['signal'].replace('_', ' ')} reste fragile.")
    if transcript_words and transcript_fillers:
        avg_words = sum(transcript_words) / len(transcript_words)
        avg_fillers = sum(transcript_fillers) / len(transcript_fillers)
        if avg_words > 0 and (avg_fillers / avg_words) > 0.03:
            coaching_priorities.append("Epure le debit: trop de fillers polluent encore le message.")

    return {
        "user_id": user_id,
        "updated_at": int(time.time()),
        "session_count": len(sessions),
        "recurrent_weak_dimensions": weak_dimensions,
        "strong_dimensions": strong_dimensions,
        "nonverbal_focus": nonverbal_focus,
        "coaching_priorities": coaching_priorities[:4],
    }


def _persist_user_profile(user_id: str, progress: dict | None = None) -> tuple[dict, str]:
    progress = progress or _aggregate_user_progress(user_id)
    profile = progress.get("profile_summary") or _build_profile_summary_from_sessions(user_id, progress.get("sessions") or [])
    user_dir = DATA / "assets" / "coach_users" / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    out_path = user_dir / "progress_profile.json"
    out_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return profile, str(out_path.relative_to(ROOT).as_posix())


def _read_saved_session_trace(session_id: str) -> list[dict]:
    trace_path = DATA / "assets" / "coach_sessions" / session_id / "session_trace.json"
    if not trace_path.exists():
        return []
    try:
        payload = json.loads(trace_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    trace = payload.get("trace") if isinstance(payload, dict) else None
    return trace if isinstance(trace, list) else []


def _aggregate_user_progress(user_id: str) -> dict:
    sessions = []

    for session in COACH_SESSIONS.values():
        uid = str(session.get("user_id") or "anonymous")
        if uid != user_id:
            continue
        sessions.append(build_session_summary(session))

    for saved in _iter_saved_coach_summaries():
        if str(saved.get("user_id") or "anonymous") != user_id:
            continue
        sessions.append(saved)

    dedup: dict[str, dict] = {}
    for item in sessions:
        session_id = str(item.get("session_id") or "")
        if session_id:
            dedup[session_id] = item
    sessions = sorted(dedup.values(), key=lambda item: int(item.get("generated_at") or 0))

    dim_series: dict[str, list[dict]] = {}
    for session in sessions:
        ts = int(session.get("generated_at") or 0)
        progression = session.get("progression") or {}
        for dim, payload in progression.items():
            dim_series.setdefault(dim, []).append(
                {
                    "ts": ts,
                    "session_id": session.get("session_id"),
                    "latest": payload.get("latest"),
                    "delta": payload.get("delta"),
                    "trend": payload.get("trend"),
                }
            )

    profile_summary = _build_profile_summary_from_sessions(user_id, sessions)
    return {
        "user_id": user_id,
        "session_count": len(sessions),
        "sessions": sessions,
        "dimension_series": dim_series,
        "profile_summary": profile_summary,
        "updated_at": int(time.time()),
    }


def _default_rubric(vertical: str, target: str = "investor") -> dict:
    """Return rubric weights. Uses pitch target if provided, falls back to vertical."""
    # If a target is explicitly given, use rubrics catalogue
    if target and target != "investor":
        return _rubric_weights_for_target(target)
    # Legacy vertical fallback
    if vertical == "investor_pitch":
        return _rubric_weights_for_target("investor")
    return {
        "problem": 0.2,
        "solution": 0.2,
        "traction": 0.2,
        "team": 0.2,
        "ask": 0.2,
    }


def _dimension_question(dim_name: str) -> str:
    prompts = {
        "problem": "Quel est le probleme client le plus douloureux, concret et chiffre que vous resolvez ?",
        "solution": "En quoi votre solution est-elle 10x meilleure que l'alternative actuelle ?",
        "market": "Quel est votre TAM/SAM/SOM avec des hypotheses chiffre'es simples ?",
        "traction": "Quelles metriques de traction recentes prouvent l'adoption (croissance, retention, revenus) ?",
        "business_model": "Qui paie, combien, et avec quelle marge brute aujourd'hui ?",
        "team": "Pourquoi votre equipe est-elle la mieux placee pour gagner ce marche ?",
        "ask": "Quel montant levez-vous, pour quels jalons precis sur 18 mois ?",
        "unique_insight": "Pourquoi maintenant ? Quel insight unique avez-vous avant les autres ?",
    }
    return prompts.get(dim_name, "Peux-tu preciser ce point avec un exemple concret et chiffre ?")


_JURY_OPENERS: dict[str, dict[str, str]] = {
    "investor": {
        "fr": "Bonjour. Présentez-moi votre startup en 90 secondes : problème, solution, traction, ask.",
        "en": "Hello. Give me your 90-second pitch: problem, solution, traction, and ask.",
    },
    "yc": {
        "fr": "Allez-y. Quel est votre produit, qui l'utilise, et quelle est votre croissance hebdomadaire ?",
        "en": "Go ahead. What does your product do, who uses it, and what's your week-over-week growth?",
    },
    "hec": {
        "fr": "Bienvenue. Présentez votre projet en commençant par la vision long terme et l'impact que vous souhaitez créer.",
        "en": "Welcome. Present your project starting with your long-term vision and the impact you aim to create.",
    },
    "station_f": {
        "fr": "Bonjour. Dites-nous en 2 minutes ce que vous construisez, pour qui en France, et où vous en êtes.",
        "en": "Hello. Tell us in 2 minutes what you are building, for whom in France, and where you stand today.",
    },
    "vc_series_a": {
        "fr": "Bonjour. Commencez par vos métriques clés : ARR, croissance MoM, churn, et pourquoi maintenant pour la Série A.",
        "en": "Hello. Start with your key metrics: ARR, MoM growth, churn, and why now for Series A.",
    },
    "angel": {
        "fr": "Bonjour. Racontez-moi l'histoire du projet — pourquoi vous, pourquoi ce problème, et où vous en êtes.",
        "en": "Hello. Tell me the story of this project — why you, why this problem, and where you are today.",
    },
    "corporate": {
        "fr": "Bonjour. Présentez votre solution et expliquez concrètement comment elle s'intègre dans nos processus métier.",
        "en": "Hello. Present your solution and explain concretely how it fits into our business processes.",
    },
}


def _initial_coach_question(sample: dict | None, target: str = "investor", language: str = "fr") -> str:
    from src.domain.pitch import PitchContext
    from src.domain.scoring import dimension_question
    if not sample:
        return _JURY_OPENERS.get(target, _JURY_OPENERS["investor"]).get(language, _JURY_OPENERS["investor"]["fr"])
    dimensions = ((sample.get("content_analysis") or {}).get("dimensions") or {})
    if not dimensions:
        return _JURY_OPENERS.get(target, _JURY_OPENERS["investor"]).get(language, _JURY_OPENERS["investor"]["fr"])
    weakest = min(dimensions.items(), key=lambda item: float(item[1] or 0.0))[0]
    ctx = PitchContext(target=target, language=language)
    return dimension_question(weakest, ctx)


def _initial_coach_question_for_mode(
    sample: dict | None,
    pitch_mode: str,
    pitch_script: str,
    target: str = "investor",
    language: str = "fr",
) -> str:
    lang = language if language in {"fr", "en"} else "fr"
    if pitch_mode == "pitch_only":
        if lang == "en":
            return "Ready when you are — click the mic and start your pitch."
        return "C'est parti ! Lance ton pitch quand tu es prêt — clique sur le micro."
    if pitch_mode == "pitch_qa":
        if lang == "en":
            return "Deliver your full pitch. When you're done, click the mic to submit, then I'll take over with questions."
        return "Lance ton pitch en entier. Quand tu termines, clique sur le micro pour envoyer, puis l'IA prendra le relais pour les questions."
    if pitch_script:
        words = pitch_script.lower().split()
        mention_traction = any(w in words for w in ["traction", "users", "clients", "revenue", "arr", "mrr", "chiffre"])
        mention_market = any(w in words for w in ["market", "marche", "tam", "sam", "som", "milliard", "billion"])
        mention_team = any(w in words for w in ["team", "equipe", "fondateur", "founder", "co-founder", "cto", "ceo"])
        # Pick the most important missing element, then use jury-specific phrasing
        from src.domain.pitch import PitchContext
        from src.domain.scoring import dimension_question
        ctx = PitchContext(target=target, language=lang)
        if not mention_traction:
            return f"J'ai lu ton pitch. {dimension_question('traction', ctx)}" if lang == "fr" else f"I read your pitch. {dimension_question('traction', ctx)}"
        if not mention_market:
            return f"J'ai lu ton pitch. {dimension_question('market', ctx)}" if lang == "fr" else f"I read your pitch. {dimension_question('market', ctx)}"
        if not mention_team:
            return f"J'ai lu ton pitch. {dimension_question('team', ctx)}" if lang == "fr" else f"I read your pitch. {dimension_question('team', ctx)}"
        return f"J'ai lu ton pitch. {dimension_question('unique_insight', ctx)}" if lang == "fr" else f"I read your pitch. {dimension_question('unique_insight', ctx)}"
    return _initial_coach_question(sample, target=target, language=lang)


def _rubric_weighted_score(summary: dict, rubric: dict[str, float]) -> float | None:
    progression = summary.get("progression") or {}
    if not progression:
        return None

    total_weight = 0.0
    weighted = 0.0
    for dim, weight in rubric.items():
        dim_payload = progression.get(dim) or {}
        latest = dim_payload.get("latest")
        if latest is None:
            continue
        total_weight += float(weight)
        weighted += float(weight) * float(latest)

    if total_weight <= 0.0:
        return None
    return round(weighted / total_weight, 1)


def _session_improvement_plan(session: dict) -> tuple[dict, float, dict, dict]:
    turns = list(session.get("turns") or [])
    latest = (turns[-1].get("analysis") or {}) if turns else {}
    dimensions = latest.get("dimensions") or {}
    substance_score = float(latest.get("substance_score") or 0.0)

    transcript_text = " ".join(str((turn.get("transcript") or "")).strip() for turn in turns).strip()
    words = re.findall(r"\b\w+\b", transcript_text.lower())
    fillers = sum(1 for word in words if word in {"euh", "hum", "ben", "donc", "genre", "voila"})
    transcript_stats = {
        "total_words": len(words),
        "lexical_diversity_pct": round((len(set(words)) / len(words)) * 100.0, 1) if words else 0.0,
        "filler_ratio_pct": round((fillers / len(words)) * 100.0, 1) if words else 0.0,
    }

    plan = build_improvement_loop_payload(
        dimensions=dimensions,
        substance_score=substance_score,
        transcript_stats=transcript_stats,
        persona=str(session.get("vertical") or "investor_pitch"),
        turns=turns,
        target=str((session.get("pitch_context") or {}).get("target") or "investor"),
    )
    return plan, substance_score, dimensions, transcript_stats


# ---------------------------------------------------------------------------
# Live-turn signal & rebound helpers
# ---------------------------------------------------------------------------

def _weak_dimensions(dimensions: dict[str, float]) -> list[tuple[str, float]]:
    ranked = sorted(dimensions.items(), key=lambda item: float(item[1] or 0.0))
    return ranked[:4]


def _build_turn_rebound(
    transcript_text: str,
    session: dict,
    content_payload: dict,
    fallback_feedback: dict,
) -> dict:
    dimensions = content_payload.get("dimensions") or {}
    weak = _weak_dimensions(dimensions)
    asked_dims = set(session.get("asked_dimensions") or [])

    target_dim = None
    for dim_name, score in weak:
        if score < 60 and dim_name not in asked_dims:
            target_dim = dim_name
            break
    if target_dim is None and weak:
        target_dim = weak[0][0]

    if target_dim:
        asked_dims.add(target_dim)
    session["asked_dimensions"] = sorted(asked_dims)

    missing = [
        {
            "dimension": dim,
            "score": round(float(score), 1),
            "hint": _dimension_question(dim),
        }
        for dim, score in weak
        if float(score) < 65
    ]

    criticals = fallback_feedback.get("critical_points") or []
    advice = fallback_feedback.get("concrete_advice") or []
    highlights = fallback_feedback.get("highlights") or []

    rebound_question = _dimension_question(target_dim) if target_dim else "Peux-tu détailler ta réponse avec un exemple réel ?"
    coach_rebound = {
        "ack": highlights[0] if highlights else "Merci, j'ai bien noté ton point.",
        "missing_elements": missing,
        "critical_points": criticals[:2],
        "advice": advice[:2],
        "next_question": rebound_question,
        "transcript_excerpt": transcript_text[:280],
    }
    return coach_rebound


def _extract_live_signals(transcript_text: str, session_mode: str = "standard") -> dict:
    text = str(transcript_text or "").strip()
    lower = text.lower()
    words = re.findall(r"\b\w+\b", lower)
    total_words = len(words)

    filler_tokens = {
        "euh", "heu", "hum", "ben", "du coup", "genre", "voila",
        "uh", "um", "like", "you know", "actually",
    }
    weak_markers = {
        "peut-etre", "je pense", "j'imagine", "kind of", "sort of", "maybe", "i guess",
    }

    filler_count = 0
    for token in filler_tokens:
        if " " in token:
            filler_count += lower.count(token)
        else:
            filler_count += sum(1 for w in words if w == token)

    weak_count = 0
    for token in weak_markers:
        if " " in token:
            weak_count += lower.count(token)
        else:
            weak_count += sum(1 for w in words if w == token)

    hesitation_repeats = sum(1 for i in range(1, len(words)) if words[i] == words[i - 1])
    rhetorical_question = text.endswith("?") and total_words <= 20
    likely_pause = ("..." in text) or (total_words <= 6)
    filler_ratio_pct = round((filler_count / total_words) * 100.0, 1) if total_words else 0.0

    jury_interrupt = bool(
        session_mode == "live_training"
        and (
            filler_ratio_pct >= 8.0
            or hesitation_repeats >= 2
            or weak_count >= 2
        )
    )

    interrupt_reason = None
    if jury_interrupt:
        if filler_ratio_pct >= 8.0:
            interrupt_reason = "too_many_fillers"
        elif hesitation_repeats >= 2:
            interrupt_reason = "hesitation_pattern"
        else:
            interrupt_reason = "weak_conviction_markers"

    return {
        "mode": session_mode,
        "word_count": total_words,
        "filler_count": filler_count,
        "filler_ratio_pct": filler_ratio_pct,
        "hesitation_repeats": hesitation_repeats,
        "weak_marker_count": weak_count,
        "rhetorical_question": rhetorical_question,
        "likely_pause": likely_pause,
        "jury_interrupt": jury_interrupt,
        "interrupt_reason": interrupt_reason,
    }


def _sanitize_streamed_question(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    question_match = re.search(r"([^?]{8,220}\?)", cleaned)
    if question_match:
        cleaned = question_match.group(1).strip()
    if len(cleaned) > 260:
        cleaned = cleaned[:260].rstrip(" .,!;")
    if "?" not in cleaned:
        cleaned = cleaned.rstrip(" .,!;") + " ?"
    return cleaned


def _fallback_live_question(session: dict) -> str:
    turns = session.get("turns") or []
    if not turns:
        return str(session.get("next_question") or "Peux-tu préciser ton avantage principal en une phrase ?")
    latest = turns[-1]
    dims = ((latest.get("analysis") or {}).get("dimensions") or {})
    if not dims:
        return str(session.get("next_question") or "Peux-tu préciser ton avantage principal en une phrase ?")
    asked_dims = set(session.get("asked_dimensions") or [])
    ranked = sorted(dims.items(), key=lambda item: float(item[1] or 0.0))
    weakest = None
    for dim_name, _score in ranked:
        if dim_name not in asked_dims:
            weakest = dim_name
            break
    if weakest is None:
        weakest = ranked[0][0]
    asked_dims.add(weakest)
    session["asked_dimensions"] = sorted(asked_dims)
    return _dimension_question(weakest)


def _normalize_question_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _is_redundant_question(candidate: str, history: list[str]) -> bool:
    cand = _normalize_question_text(candidate)
    if not cand:
        return True
    recent = [_normalize_question_text(q) for q in history[-4:] if q]
    if cand in recent:
        return True
    cand_tokens = set(re.findall(r"\w+", cand))
    if not cand_tokens:
        return True
    for prev in recent:
        prev_tokens = set(re.findall(r"\w+", prev))
        if not prev_tokens:
            continue
        overlap = len(cand_tokens & prev_tokens) / max(1, len(cand_tokens | prev_tokens))
        if overlap >= 0.82:
            return True
    return False


def _discover_avatar_clips() -> dict:
    expressions = ["neutral", "nodding", "frowning", "questioning", "approving"]
    exts = {".mp4", ".webm", ".mov", ".m4v"}
    root = DATA / "assets" / "avatar_clips"
    by_expr: dict[str, list[str]] = {name: [] for name in expressions}

    if root.exists():
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            low_stem = p.stem.lower()
            low_parts = [part.lower() for part in p.parts]
            matched = None
            for expr in expressions:
                if expr in low_stem or expr in low_parts:
                    matched = expr
                    break
            if matched is None:
                matched = "neutral"
            rel = str(p.relative_to(ROOT).as_posix())
            by_expr[matched].append(rel)

    base_candidates = [
        DATA / "assets" / "coach_base_video.mp4",
        DATA / "assets" / "coach_base_video_raw.mp4",
    ]
    base_video = next((p for p in base_candidates if p.exists()), None)
    base_rel = str(base_video.relative_to(ROOT).as_posix()) if base_video else None

    for expr in expressions:
        by_expr[expr].sort()
        if not by_expr[expr] and base_rel:
            by_expr[expr] = [base_rel]

    return {
        "root": str(root.relative_to(ROOT).as_posix()) if root.exists() else None,
        "expressions": expressions,
        "base_video": base_rel,
        "clips": by_expr,
    }