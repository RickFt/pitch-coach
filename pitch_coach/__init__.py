"""Stable entry point for the pitch coach engine.

Import this package from another project. It has no Flask, database, or model
dependency. The web application still lives in ``src.dashboard``.
"""

from src.domain.coach import CoachRebound, CoachSession, CoachTurn, LiveSignals
from src.domain.pitch import (
    DEFAULT_RUBRIC_MINIMUMS,
    DEFAULT_RUBRIC_WEIGHTS,
    DIMENSION_NAMES,
    DimensionScores,
    PitchAnalysis,
    PitchContext,
)
from src.domain.rubrics import get_minimums, get_persona, get_rubric, get_weights
from src.domain.scoring import (
    build_rebound,
    dimension_question,
    extract_live_signals,
    fallback_question,
    is_redundant_question,
)

__version__ = "0.1.1"

__all__ = [
    "CoachRebound",
    "CoachSession",
    "CoachTurn",
    "DEFAULT_RUBRIC_MINIMUMS",
    "DEFAULT_RUBRIC_WEIGHTS",
    "DIMENSION_NAMES",
    "DimensionScores",
    "LiveSignals",
    "PitchAnalysis",
    "PitchContext",
    "build_rebound",
    "dimension_question",
    "extract_live_signals",
    "fallback_question",
    "get_minimums",
    "get_persona",
    "get_rubric",
    "get_weights",
    "is_redundant_question",
]
