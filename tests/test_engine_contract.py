"""Contracts another project can rely on when it imports pitch_coach."""
from __future__ import annotations

import pitch_coach
from pitch_coach import (
    DIMENSION_NAMES,
    DimensionScores,
    PitchContext,
    dimension_question,
    extract_live_signals,
    get_minimums,
    get_rubric,
    get_weights,
)
from src.domain.rubrics import RUBRICS


def test_public_version_is_set():
    assert pitch_coach.__version__ == "0.1.1"


def test_every_rubric_covers_the_eight_dimensions():
    for name, rubric in RUBRICS.items():
        weights = rubric["weights"]
        minimums = rubric["minimums"]
        assert set(weights) == set(DIMENSION_NAMES), name
        assert set(minimums) == set(DIMENSION_NAMES), name
        assert abs(sum(weights.values()) - 1.0) < 1e-9, name


def test_unknown_jury_uses_the_investor_rubric():
    assert get_rubric("inconnu") is RUBRICS["investor"]
    assert get_weights("inconnu") == get_weights("investor")
    assert get_minimums("inconnu") == get_minimums("investor")


def test_question_follows_the_jury_language():
    french = dimension_question("traction", PitchContext(target="investor", language="fr"))
    english = dimension_question("traction", PitchContext(target="yc", language="en"))
    assert "?" in french
    assert "?" in english
    assert english != french


def test_scores_stay_inside_zero_and_one_hundred():
    scores = DimensionScores(problem=140, traction=-5, market=float("nan"))
    assert scores.problem == 100.0
    assert scores.traction == 0.0
    assert scores.market == 0.0
    assert 0.0 <= scores.weighted_score() <= 100.0


def test_accented_french_markers_are_counted():
    signals = extract_live_signals("Peut-être que voilà, euh, je pense que ça tient.", "standard")
    assert signals.weak_marker_count >= 2
    assert signals.filler_count >= 2
    assert signals.word_count > 0
