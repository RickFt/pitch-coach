"""Unit tests for the hexagonal domain layer (pure Python — no Flask, no DB)."""
from __future__ import annotations

import pytest

from src.domain.pitch import (
    DEFAULT_RUBRIC_MINIMUMS,
    DEFAULT_RUBRIC_WEIGHTS,
    DIMENSION_NAMES,
    DimensionScores,
    PitchAnalysis,
)
from src.domain.coach import CoachRebound, CoachSession, CoachTurn, LiveSignals
from src.domain.scoring import (
    build_rebound,
    dimension_question,
    extract_live_signals,
    fallback_question,
    is_redundant_question,
)


# ─────────────────────────────────────────────────────────────────────────────
# DimensionScores
# ─────────────────────────────────────────────────────────────────────────────

class TestDimensionScores:
    def _sample(self, **overrides) -> DimensionScores:
        base = {k: 50.0 for k in DIMENSION_NAMES}
        base.update(overrides)
        return DimensionScores(**base)

    def test_as_dict_keys(self):
        d = self._sample()
        assert set(d.as_dict().keys()) == set(DIMENSION_NAMES)

    def test_from_dict_roundtrip(self):
        d = self._sample(problem=30.0, market=20.0)
        d2 = DimensionScores.from_dict(d.as_dict())
        assert d2.problem == 30.0
        assert d2.market == 20.0

    def test_weighted_score_uniform(self):
        # All dims at 60 → weighted score ≈ 60
        d = self._sample(**{k: 60.0 for k in DIMENSION_NAMES})
        assert abs(d.weighted_score() - 60.0) < 0.01

    def test_weighted_score_custom_weights(self):
        d = self._sample(traction=100.0, **{k: 0.0 for k in DIMENSION_NAMES if k != "traction"})
        score = d.weighted_score({"traction": 1.0})
        assert score == pytest.approx(100.0)

    def test_weak_dimensions_sorted(self):
        d = self._sample(market=10.0, ask=20.0, problem=90.0)
        weak = d.weak_dimensions(top_n=2)
        assert weak[0][0] == "market"
        assert weak[1][0] == "ask"

    def test_fails_minimums(self):
        d = self._sample(problem=10.0, market=5.0)
        failed = d.fails_minimums()
        assert "problem" in failed
        assert "market" in failed
        # dims at 50 should be fine for most minimums
        assert "solution" not in failed

    def test_fails_minimums_empty_when_all_pass(self):
        d = self._sample(**{k: 99.0 for k in DIMENSION_NAMES})
        assert d.fails_minimums() == []


# ─────────────────────────────────────────────────────────────────────────────
# PitchAnalysis
# ─────────────────────────────────────────────────────────────────────────────

class TestPitchAnalysis:
    def _dims(self) -> DimensionScores:
        return DimensionScores(**{k: 50.0 for k in DIMENSION_NAMES})

    def test_as_content_payload_keys(self):
        a = PitchAnalysis(substance_score=60.0, dimensions=self._dims())
        p = a.as_content_payload()
        assert "substance_score" in p
        assert "dimensions" in p
        assert set(p["dimensions"].keys()) == set(DIMENSION_NAMES)

    def test_from_content_payload_roundtrip(self):
        payload = {
            "substance_score": 72.5,
            "dimensions": {k: 55.0 for k in DIMENSION_NAMES},
            "evidence": {"traction": "10k MRR"},
        }
        fb = {
            "highlights": ["Bon point."],
            "critical_points": ["Manque de chiffres."],
            "concrete_advice": ["Ajouter un exemple."],
        }
        a = PitchAnalysis.from_content_payload(payload, fb)
        assert a.substance_score == 72.5
        assert a.dimensions.traction == 55.0
        assert a.highlights == ["Bon point."]
        assert a.critical_points == ["Manque de chiffres."]

    def test_fallback_produces_valid_object(self):
        a = PitchAnalysis.fallback("Notre startup aide les PME à réduire leurs coûts.")
        assert 0 < a.substance_score <= 100
        assert len(a.critical_points) > 0
        assert isinstance(a.dimensions, DimensionScores)


# ─────────────────────────────────────────────────────────────────────────────
# CoachSession / CoachTurn
# ─────────────────────────────────────────────────────────────────────────────

class TestCoachSession:
    def _session(self) -> CoachSession:
        return CoachSession(session_id="s-test", user_id="u-test")

    def test_append_turn_updates_next_question(self):
        sess = self._session()
        rebound = CoachRebound(ack="OK", next_question="Quel est le marché ?")
        turn = CoachTurn(turn_index=1, turn_kind="qa", transcript="blah", coach_rebound=rebound)
        sess.append_turn(turn)
        assert sess.next_question == "Quel est le marché ?"
        assert len(sess.turns) == 1

    def test_append_turn_live_training_updates_phase(self):
        sess = self._session()
        sess.session_mode = "live_training"
        sess.session_phase = "pitch"
        turn = CoachTurn(turn_index=1, turn_kind="pitch_live", transcript="blah")
        sess.append_turn(turn)
        assert sess.session_phase == "qa"

    def test_append_turn_question_history_capped(self):
        sess = self._session()
        for i in range(12):
            rebound = CoachRebound(ack="OK", next_question=f"Question {i} ?")
            turn = CoachTurn(turn_index=i, turn_kind="qa", transcript="blah", coach_rebound=rebound)
            sess.append_turn(turn)
        assert len(sess.question_history) <= 8

    def test_reset_stream_state(self):
        sess = self._session()
        sess.live_stream = {"chunk_count": 5, "cumulative_transcript": "text"}
        sess.reset_stream_state("last text")
        assert sess.live_stream["chunk_count"] == 0
        assert sess.live_stream["cumulative_transcript"] == ""
        assert sess.live_stream["last_final_transcript"] == "last text"

    def test_append_trace_stores_entry(self):
        sess = self._session()
        sess.append_trace("turn_analyzed", status="ok", turn_index=1)
        assert len(sess.pipeline_trace) == 1
        assert sess.pipeline_trace[0]["name"] == "turn_analyzed"

    def test_to_dict_roundtrip_preserves_turns(self):
        sess = self._session()
        turn = CoachTurn(turn_index=1, turn_kind="qa", transcript="test")
        sess.append_turn(turn)
        d = sess.to_dict()
        assert len(d["turns"]) == 1
        assert d["turns"][0]["transcript"] == "test"

    def test_from_dict_restores_session_mode(self):
        d = {
            "session_id": "s1", "user_id": "u1",
            "session_mode": "live_training", "session_phase": "qa",
            "turns": [], "asked_dimensions": [], "question_history": [],
            "next_question": "Q?", "pipeline_trace": [], "created_at": 0,
        }
        sess = CoachSession.from_dict(d)
        assert sess.session_mode == "live_training"
        assert sess.session_phase == "qa"


# ─────────────────────────────────────────────────────────────────────────────
# Domain scoring service
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractLiveSignals:
    def test_filler_detection(self):
        sig = extract_live_signals("euh ben euh je sais pas euh", "standard")
        assert sig.filler_count >= 3

    def test_jury_interrupt_only_in_live_training(self):
        text = "euh ben euh genre 10x mieux euh hum"
        s_std = extract_live_signals(text, "standard")
        s_lt  = extract_live_signals(text, "live_training")
        assert not s_std.jury_interrupt
        assert s_lt.jury_interrupt

    def test_hesitation_detection(self):
        sig = extract_live_signals("le le le produit aide les les clients", "standard")
        assert sig.hesitation_repeats >= 2

    def test_weak_markers(self):
        sig = extract_live_signals("peut-etre je pense kind of sort of", "live_training")
        assert sig.weak_marker_count >= 2

    def test_empty_transcript(self):
        sig = extract_live_signals("", "standard")
        assert sig.word_count == 0
        assert sig.filler_ratio_pct == 0.0

    def test_as_dict_has_all_keys(self):
        sig = extract_live_signals("hello world", "standard")
        d = sig.as_dict()
        for key in ("word_count", "filler_count", "filler_ratio_pct", "hesitation_repeats",
                    "weak_marker_count", "jury_interrupt", "interrupt_reason"):
            assert key in d


class TestBuildRebound:
    def _analysis(self, **dim_overrides) -> PitchAnalysis:
        base = {k: 55.0 for k in DIMENSION_NAMES}
        base.update(dim_overrides)
        dims = DimensionScores(**base)
        return PitchAnalysis(
            substance_score=60.0, dimensions=dims,
            highlights=["Bon point."], critical_points=["Manque de chiffres."],
            concrete_advice=["Exemple."],
        )

    def test_targets_weakest_unasked_dimension(self):
        sess = CoachSession(session_id="s", user_id="u")
        analysis = self._analysis(market=10.0)
        rebound = build_rebound("pitch text", sess, analysis)
        assert "market" in sess.asked_dimensions
        assert rebound.next_question  # not empty

    def test_skips_already_asked(self):
        sess = CoachSession(session_id="s", user_id="u", asked_dimensions=["market"])
        analysis = self._analysis(market=10.0, ask=20.0)
        rebound = build_rebound("pitch text", sess, analysis)
        assert "ask" in sess.asked_dimensions

    def test_rebound_as_dict_keys(self):
        sess = CoachSession(session_id="s", user_id="u")
        analysis = self._analysis()
        rebound = build_rebound("text", sess, analysis)
        d = rebound.as_dict()
        for key in ("ack", "next_question", "missing_elements", "critical_points", "advice"):
            assert key in d


class TestFallbackQuestion:
    def test_returns_string(self):
        sess = CoachSession(session_id="s", user_id="u")
        q = fallback_question(sess)
        assert isinstance(q, str) and len(q) > 0

    def test_uses_next_question_when_no_turns(self):
        sess = CoachSession(session_id="s", user_id="u", next_question="Quel est votre marché ?")
        q = fallback_question(sess)
        assert q == "Quel est votre marché ?"


class TestIsRedundantQuestion:
    def test_exact_match(self):
        assert is_redundant_question("Quel est ton marché ?", ["Quel est ton marché ?"])

    def test_high_overlap(self):
        # Same question repeated verbatim should be detected as redundant.
        assert is_redundant_question(
            "Quel est votre marché total adressable ?",
            ["Quel est votre marché total adressable ?"],
        )

    def test_different_question(self):
        assert not is_redundant_question(
            "Pourquoi maintenant ?",
            ["Quel est votre marché ?", "Qui est l'équipe ?"],
        )

    def test_empty_history(self):
        assert not is_redundant_question("Nouvelle question ?", [])

    def test_empty_candidate(self):
        assert is_redundant_question("", ["Quel est votre marché ?"])


class TestDimensionQuestion:
    def test_known_dimension(self):
        q = dimension_question("market")
        assert "?" in q
        assert len(q) > 10

    def test_unknown_dimension_returns_fallback(self):
        q = dimension_question("unknown_dim_xyz")
        assert "?" in q
