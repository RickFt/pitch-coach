from __future__ import annotations

from src.dashboard.coach_live import (
    build_improvement_loop_payload,
    build_session_diagnostics,
    build_session_summary,
    compute_dimension_consistency,
    compute_dimension_progression,
)


def test_compute_dimension_progression_detects_improvement_and_regression():
    turns = [
        {
            "analysis": {
                "dimensions": {
                    "problem": 45,
                    "solution": 60,
                }
            }
        },
        {
            "analysis": {
                "dimensions": {
                    "problem": 62,
                    "solution": 55,
                }
            }
        },
    ]

    progression = compute_dimension_progression(turns)
    assert progression["problem"]["trend"] == "improved"
    assert progression["problem"]["delta"] == 17.0
    assert progression["solution"]["trend"] == "regressed"
    assert progression["solution"]["delta"] == -5.0


def test_build_session_summary_includes_stats_and_feedback():
    session = {
        "session_id": "sess_001",
        "sample_id": "sample_001",
        "turns": [
            {
                "transcript": "Bonjour, je presente un probleme clair et un debut de solution.",
                "analysis": {
                    "substance_score": 48,
                    "dimensions": {
                        "problem": 45,
                        "solution": 50,
                        "traction": 42,
                    },
                    "nonverbal": {
                        "posture_score": 51,
                        "eye_contact_score": 49,
                        "gesture_score": 47,
                    },
                },
            },
            {
                "transcript": "Nous avons maintenant 12 clients pilotes et 18 pourcent de retention hebdomadaire.",
                "analysis": {
                    "substance_score": 67,
                    "dimensions": {
                        "problem": 66,
                        "solution": 63,
                        "traction": 61,
                    },
                    "nonverbal": {
                        "posture_score": 63,
                        "eye_contact_score": 64,
                        "gesture_score": 58,
                    },
                },
            },
        ],
    }

    summary = build_session_summary(session)

    assert summary["session_id"] == "sess_001"
    assert summary["turn_count"] == 2
    assert summary["global_trend"] in {"improved", "stable", "regressed"}
    assert "progression" in summary
    assert "nonverbal" in summary
    assert "transcript_stats" in summary
    assert summary["latest_substance_score"] == 67.0
    assert summary["transcript_stats"]["total_words"] > 0
    assert "written_feedback" in summary
    assert "dimension_consistency" in summary


def test_compute_dimension_consistency_grades():
    # 4 turns: problem is very stable → grade A; traction swings wildly → grade D
    turns = [
        {"analysis": {"dimensions": {"problem": 60, "traction": 20}}},
        {"analysis": {"dimensions": {"problem": 61, "traction": 80}}},
        {"analysis": {"dimensions": {"problem": 62, "traction": 22}}},
        {"analysis": {"dimensions": {"problem": 60, "traction": 78}}},
    ]
    consistency = compute_dimension_consistency(turns)

    assert "problem" in consistency
    assert "traction" in consistency
    assert consistency["problem"]["consistency_grade"] == "A"
    assert consistency["traction"]["consistency_grade"] in ("C", "D")
    assert consistency["problem"]["sample_count"] == 4


def test_build_session_diagnostics_has_per_turn_and_session_level():
    session = {
        "session_id": "sess_dx",
        "user_id": "u_dx",
        "vertical": "investor_pitch",
        "turns": [
            {
                "transcript": "euh euh euh donc voila notre startup euh",
                "analysis": {
                    "substance_score": 18,
                    "dimensions": {"problem": 22, "solution": 25, "traction": 18},
                },
            },
            {
                "transcript": "Nous avons 200 clients actifs et 30 pourcent de croissance mensuelle.",
                "analysis": {
                    "substance_score": 80,
                    "dimensions": {"problem": 75, "solution": 70, "traction": 82},
                },
            },
        ],
    }

    report = build_session_diagnostics(session)

    assert report["session_id"] == "sess_dx"
    assert report["turn_count"] == 2
    assert len(report["turn_diagnostics"]) == 2
    # First turn has lots of fillers + low substance → warnings/errors
    t0 = report["turn_diagnostics"][0]
    assert t0["error_count"] + t0["warning_count"] > 0
    # LSP diagnostics should have severity fields
    for diag in t0["diagnostics"]:
        assert diag["severity"] in ("info", "warning", "error")
        assert "message" in diag
    # Large swing between turns → consistency check
    assert "dimension_consistency" in report
    # Session-level diagnostics generated due to huge variance
    assert "session_diagnostics" in report


def test_improvement_loop_includes_exam_verdict_and_rubric_spec():
    dimensions = {
        "problem": 38,
        "solution": 74,
        "market": 61,
        "traction": 33,
        "business_model": 49,
        "team": 57,
        "ask": 35,
        "unique_insight": 58,
    }
    transcript_stats = {
        "total_words": 31,
        "filler_ratio_pct": 12.0,
        "lexical_diversity_pct": 62.0,
    }

    payload = build_improvement_loop_payload(
        dimensions=dimensions,
        substance_score=47.0,
        transcript_stats=transcript_stats,
        persona="investor_pitch",
    )

    assert "exam_verdict" in payload
    verdict = payload["exam_verdict"]
    assert verdict["label"] in {"not_ready", "practice_ready", "investor_ready"}
    assert "dimension_floors" in verdict["gates"]
    assert "rubric_weighted_score" in verdict
    assert "rubric_spec" in payload
    assert "problem" in payload["rubric_spec"]
    assert payload["rubric_spec"]["problem"]["weight"] > 0


def test_improvement_loop_targeted_training_has_objectives_and_criteria():
    payload = build_improvement_loop_payload(
        dimensions={"problem": 25, "solution": 40, "traction": 30},
        substance_score=34.0,
        transcript_stats={"total_words": 70, "filler_ratio_pct": 5.0, "lexical_diversity_pct": 71.0},
    )

    targeted = payload["targeted_training"]
    assert targeted
    first = targeted[0]
    assert "objective" in first
    assert "success_criteria" in first
    assert isinstance(first.get("exercise_set"), list)


def test_improvement_loop_claim_contradictions_fail_gate():
    turns = [
        {"transcript": "Nous avons 12 clients actifs et une croissance solide."},
        {"transcript": "Aujourd'hui nous avons 180 clients actifs sur la meme offre."},
    ]
    payload = build_improvement_loop_payload(
        dimensions={"problem": 58, "solution": 61, "traction": 59, "ask": 55},
        substance_score=58.0,
        transcript_stats={"total_words": 80, "filler_ratio_pct": 3.0, "lexical_diversity_pct": 68.0},
        turns=turns,
    )

    verdict = payload["exam_verdict"]
    assert "claim_consistency" in verdict["gates"]
    assert verdict["gates"]["claim_consistency"]["pass"] is False
    assert "claim_consistency" in verdict["failed_gates"]
    assert payload["claim_consistency"]["issues"]
