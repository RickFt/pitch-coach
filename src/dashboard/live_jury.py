from __future__ import annotations

import re
import time
import uuid
from typing import Any

_JUROR_ARCHETYPES: dict[str, dict[str, Any]] = {
    "friendly_operator": {
        "label": "Friendly Operator",
        "style": "constructive",
        "base_strictness": 0.35,
        "focus": "clarity",
    },
    "skeptical_investor": {
        "label": "Skeptical Investor",
        "style": "demanding",
        "base_strictness": 0.72,
        "focus": "proof",
    },
    "market_strategist": {
        "label": "Market Strategist",
        "style": "analytical",
        "base_strictness": 0.55,
        "focus": "positioning",
    },
    "finance_guardian": {
        "label": "Finance Guardian",
        "style": "risk_averse",
        "base_strictness": 0.68,
        "focus": "economics",
    },
}


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _extract_quality_signals(transcript: str, live_signals: dict[str, Any] | None) -> dict[str, float]:
    text = str(transcript or "").strip()
    words = re.findall(r"\b\w+\b", text.lower())
    length = len(words)
    numeric_tokens = len(re.findall(r"\b\d+[\d.,%kmb]*\b", text.lower()))
    keyword_hits = sum(
        1
        for token in (
            "market",
            "traction",
            "revenue",
            "margin",
            "client",
            "growth",
            "retention",
            "pilot",
            "cohort",
            "cac",
            "ltv",
        )
        if token in text.lower()
    )

    signals = live_signals or {}
    filler_ratio = float(signals.get("filler_ratio_pct") or 0.0)
    hesitations = float(signals.get("hesitation_repeats") or 0.0)
    weak_markers = float(signals.get("weak_marker_count") or 0.0)

    evidence_score = _clamp((numeric_tokens * 0.12) + (keyword_hits * 0.04), 0.0, 1.0)
    structure_score = _clamp((length / 120.0), 0.0, 1.0)
    fluency_penalty = _clamp((filler_ratio / 40.0) + (hesitations / 16.0) + (weak_markers / 22.0), 0.0, 1.0)

    return {
        "evidence": evidence_score,
        "structure": structure_score,
        "fluency_penalty": fluency_penalty,
        "length": float(length),
    }


def _nonverbal_quality(nonverbal_snapshot: dict[str, Any] | None) -> float:
    if not isinstance(nonverbal_snapshot, dict):
        return 0.5
    eye = float(nonverbal_snapshot.get("eye_contact_score") or 50.0) / 100.0
    posture = float(nonverbal_snapshot.get("posture_score") or 50.0) / 100.0
    gesture = float(nonverbal_snapshot.get("gesture_score") or 50.0) / 100.0
    return _clamp(0.45 * eye + 0.35 * posture + 0.2 * gesture, 0.0, 1.0)


def _phase_pressure(phase: str) -> float:
    current = str(phase or "qa")
    if current == "pitch_live":
        return 0.25
    if current == "qa":
        return 0.38
    return 0.3


def initialize_live_jury(payload: dict[str, Any] | None, pitch_context: dict[str, Any] | None) -> dict[str, Any]:
    req = payload or {}
    requested_count = _safe_int(req.get("jury_size"), 3)
    jury_size = max(1, min(5, requested_count))

    preferred = req.get("jury_profiles") or []
    picked_ids: list[str] = []
    for item in preferred:
        key = str(item or "").strip()
        if key in _JUROR_ARCHETYPES and key not in picked_ids:
            picked_ids.append(key)
        if len(picked_ids) >= jury_size:
            break

    if len(picked_ids) < jury_size:
        for key in _JUROR_ARCHETYPES:
            if key not in picked_ids:
                picked_ids.append(key)
            if len(picked_ids) >= jury_size:
                break

    target = str((pitch_context or {}).get("target") or "investor").strip() or "investor"
    created_at = int(time.time())
    jurors: list[dict[str, Any]] = []
    for idx, archetype_id in enumerate(picked_ids, start=1):
        base = _JUROR_ARCHETYPES[archetype_id]
        jurors.append(
            {
                "juror_id": f"juror_{idx}_{uuid.uuid4().hex[:6]}",
                "name": f"{base['label']} #{idx}",
                "profile": archetype_id,
                "style": base["style"],
                "focus": base["focus"],
                "strictness": float(base["base_strictness"]),
                "mood": "neutral",
                "attention": 0.62,
                "last_reaction": "J'ecoute.",
                "reaction_score": 62.0,
                "last_update": created_at,
            }
        )

    return {
        "enabled": bool(req.get("enable_live_jury", True)),
        "mode": "multi" if jury_size > 1 else "single",
        "target": target,
        "created_at": created_at,
        "updated_at": created_at,
        "jurors": jurors,
        "global_temperature": 0.5,
        "round": 0,
    }


def _reaction_text(profile: str, score: float, focus: str) -> str:
    if score >= 76:
        return "Convaincant. Continue avec une preuve supplementaire precise."
    if score >= 60:
        return f"Correct sur {focus}, mais je veux plus de concret."
    if score >= 45:
        return f"Je reste sceptique: structure mieux ton argument sur {focus}."
    if profile == "finance_guardian":
        return "Risque percu eleve. Donne des chiffres finances defendables."
    return "Je ne suis pas convaincu. Apporte preuve, clarte et impact mesurable."


def update_live_jury_reactions(
    jury_state: dict[str, Any] | None,
    transcript: str,
    live_signals: dict[str, Any] | None,
    nonverbal_snapshot: dict[str, Any] | None,
    phase: str,
) -> dict[str, Any] | None:
    if not isinstance(jury_state, dict) or not jury_state.get("enabled"):
        return jury_state

    jurors = list(jury_state.get("jurors") or [])
    if not jurors:
        return jury_state

    quality = _extract_quality_signals(transcript, live_signals)
    nonverbal_score = _nonverbal_quality(nonverbal_snapshot)
    pressure = _phase_pressure(phase)

    round_idx = int(jury_state.get("round") or 0) + 1
    now_ts = int(time.time())

    for juror in jurors:
        strictness = _clamp(float(juror.get("strictness") or 0.5), 0.15, 0.9)
        previous_attention = _clamp(float(juror.get("attention") or 0.6), 0.1, 1.0)
        previous_score = float(juror.get("reaction_score") or 60.0)

        base_quality = (
            0.42 * quality["evidence"]
            + 0.28 * quality["structure"]
            + 0.30 * nonverbal_score
            - 0.55 * quality["fluency_penalty"]
        )
        stress_penalty = pressure * strictness * 0.35
        raw = _clamp(0.55 + base_quality - stress_penalty, 0.0, 1.0)
        smoothed = (0.62 * previous_score / 100.0) + (0.38 * raw)
        score = round(_clamp(smoothed, 0.0, 1.0) * 100.0, 1)

        attention = _clamp(
            previous_attention + (0.08 if score >= 62 else -0.1) - (quality["fluency_penalty"] * 0.06),
            0.1,
            1.0,
        )
        mood = "positive" if score >= 70 else "neutral" if score >= 52 else "skeptical"

        juror["reaction_score"] = score
        juror["attention"] = round(attention, 2)
        juror["mood"] = mood
        juror["last_reaction"] = _reaction_text(str(juror.get("profile") or ""), score, str(juror.get("focus") or "proof"))
        juror["last_update"] = now_ts

    avg_score = round(sum(float(j.get("reaction_score") or 0.0) for j in jurors) / len(jurors), 1)
    jury_state["round"] = round_idx
    jury_state["updated_at"] = now_ts
    jury_state["global_temperature"] = round(_clamp(1.0 - (avg_score / 100.0), 0.0, 1.0), 2)
    jury_state["global_mood"] = "supportive" if avg_score >= 70 else "mixed" if avg_score >= 52 else "tense"
    jury_state["jurors"] = jurors
    return jury_state


def compact_live_jury_state(jury_state: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(jury_state, dict):
        return {"enabled": False, "jurors": []}
    jurors = []
    for juror in jury_state.get("jurors") or []:
        if not isinstance(juror, dict):
            continue
        jurors.append(
            {
                "juror_id": juror.get("juror_id"),
                "name": juror.get("name"),
                "profile": juror.get("profile"),
                "mood": juror.get("mood"),
                "attention": juror.get("attention"),
                "reaction_score": juror.get("reaction_score"),
                "last_reaction": juror.get("last_reaction"),
            }
        )
    return {
        "enabled": bool(jury_state.get("enabled")),
        "mode": jury_state.get("mode") or "single",
        "target": jury_state.get("target") or "investor",
        "global_mood": jury_state.get("global_mood") or "neutral",
        "global_temperature": jury_state.get("global_temperature"),
        "round": jury_state.get("round") or 0,
        "jurors": jurors,
        "updated_at": jury_state.get("updated_at"),
    }
