"""Domain model: Pitch dimensions and scoring — pure Python, no framework deps."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PitchContext:
    """Contextual configuration for a coaching session."""
    # Who is judging: investor | hec | yc | station_f | vc_series_a | corporate | angel
    target: str = "investor"
    # Fundraising / admission goal: seed | series_a | mba_admission | partnership | competition
    goal: str = "seed"
    # Company stage: idea | mvp | revenue | scale
    stage: str = "mvp"
    # Sector tag: saas | fintech | deeptech | impact | other
    sector: str = "saas"
    # Max allowed speaking time in seconds
    time_limit_sec: int = 120
    # Language: fr | en
    language: str = "fr"

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "goal": self.goal,
            "stage": self.stage,
            "sector": self.sector,
            "time_limit_sec": self.time_limit_sec,
            "language": self.language,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PitchContext":
        return cls(
            target=str(d.get("target") or "investor"),
            goal=str(d.get("goal") or "seed"),
            stage=str(d.get("stage") or "mvp"),
            sector=str(d.get("sector") or "saas"),
            time_limit_sec=int(d.get("time_limit_sec") or 120),
            language=str(d.get("language") or "fr"),
        )


DIMENSION_NAMES: tuple[str, ...] = (
    "problem",
    "solution",
    "market",
    "traction",
    "business_model",
    "team",
    "ask",
    "unique_insight",
)

DEFAULT_RUBRIC_WEIGHTS: dict[str, float] = {
    "problem":        0.15,
    "solution":       0.15,
    "market":         0.12,
    "traction":       0.18,
    "business_model": 0.12,
    "team":           0.10,
    "ask":            0.12,
    "unique_insight": 0.06,
}

DEFAULT_RUBRIC_MINIMUMS: dict[str, float] = {
    "problem":        50.0,
    "solution":       50.0,
    "market":         45.0,
    "traction":       50.0,
    "business_model": 45.0,
    "team":           45.0,
    "ask":            50.0,
    "unique_insight": 40.0,
}


@dataclass
class DimensionScores:
    """Pitch content scores per dimension (0–100)."""
    problem:        float = 0.0
    solution:       float = 0.0
    market:         float = 0.0
    traction:       float = 0.0
    business_model: float = 0.0
    team:           float = 0.0
    ask:            float = 0.0
    unique_insight: float = 0.0

    def __post_init__(self) -> None:
        for name in DIMENSION_NAMES:
            value = float(getattr(self, name))
            if value != value:
                value = 0.0
            setattr(self, name, min(100.0, max(0.0, value)))

    def as_dict(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in DIMENSION_NAMES}

    @classmethod
    def from_dict(cls, d: dict) -> "DimensionScores":
        return cls(**{k: float(d.get(k) or 0.0) for k in DIMENSION_NAMES})

    def weighted_score(
        self,
        weights: dict[str, float] | None = None,
    ) -> float:
        w = weights or DEFAULT_RUBRIC_WEIGHTS
        total_w = sum(w.get(k, 0.0) for k in DIMENSION_NAMES)
        if total_w == 0.0:
            return 0.0
        raw = sum(getattr(self, k) * w.get(k, 0.0) for k in DIMENSION_NAMES)
        return round(raw / total_w, 2)

    def weak_dimensions(self, top_n: int = 4) -> list[tuple[str, float]]:
        """Return the *top_n* lowest-scoring dimensions."""
        ranked = sorted(self.as_dict().items(), key=lambda item: item[1])
        return ranked[:top_n]

    def fails_minimums(
        self,
        minimums: dict[str, float] | None = None,
    ) -> list[str]:
        """Return names of dimensions below their minimum threshold."""
        mins = minimums or DEFAULT_RUBRIC_MINIMUMS
        return [k for k in DIMENSION_NAMES if getattr(self, k) < mins.get(k, 0.0)]


@dataclass
class PitchAnalysis:
    """Result of analysing one pitch utterance."""
    substance_score: float
    dimensions:      DimensionScores
    evidence:        dict[str, object] = field(default_factory=dict)
    # Feedback from LLM / fallback
    critical_points: list[str] = field(default_factory=list)
    concrete_advice: list[str] = field(default_factory=list)
    highlights:      list[str] = field(default_factory=list)

    def as_content_payload(self) -> dict:
        return {
            "substance_score": self.substance_score,
            "dimensions":      self.dimensions.as_dict(),
            "evidence":        self.evidence,
        }

    @classmethod
    def from_content_payload(cls, payload: dict, feedback: dict | None = None) -> "PitchAnalysis":
        """Reconstruct a PitchAnalysis from the content_payload + feedback dicts used in blueprints."""
        fb = feedback or {}
        return cls(
            substance_score=float(payload.get("substance_score") or 0.0),
            dimensions=DimensionScores.from_dict(payload.get("dimensions") or {}),
            evidence=dict(payload.get("evidence") or {}),
            critical_points=list(fb.get("critical_points") or []),
            concrete_advice=list(fb.get("concrete_advice") or []),
            highlights=list(fb.get("highlights") or []),
        )

    @classmethod
    def fallback(cls, transcript: str) -> "PitchAnalysis":
        """Produce a heuristic-only analysis when LLM is unavailable."""
        import re as _re
        words = _re.findall(r"\b\w+\b", transcript.lower())
        unique_words = len(set(words))
        score = min(100.0, 20.0 + unique_words * 0.8)
        dims = DimensionScores(
            problem=50.0, solution=50.0, market=45.0, traction=45.0,
            business_model=45.0, team=50.0, ask=42.0, unique_insight=44.0,
        )
        return cls(
            substance_score=score,
            dimensions=dims,
            evidence={},
            critical_points=["La réponse manque de preuves chiffrées et de structure claire."],
            concrete_advice=["Ajoute un exemple client concret et un chiffre de traction."],
            highlights=["Le message est compréhensible."],
        )
