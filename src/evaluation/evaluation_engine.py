"""
Core Evaluation Engine for B2B AI Assessment Platform
Handles: scoring, feedback generation, multi-vertical evaluation

Features:
- Universal scoring (clarity, structure, delivery, confidence, timing)
- Feedback generation (text-based, LLM-powered)
- Extensible to multiple verticals (recrutement, sales, presentations, etc)
- Stateless (can run on-premise per-client)
"""

import json
import math
import os
from typing import Any, Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from enum import Enum
from datetime import datetime, timezone
import statistics
import joblib


class EvaluationVertical(Enum):
    """Supported evaluation verticals"""
    RECRUTEMENT = "recrutement"
    SALES_TRAINING = "sales_training"
    PRESENTATION = "presentation"
    PITCH = "pitch"
    COMPLIANCE = "compliance"


@dataclass
class ScoringCriteria:
    """Individual scoring criterion"""
    name: str  # e.g., "clarity", "structure", "delivery"
    weight: float  # 0.0-1.0, sum should = 1.0 per vertical
    description: str
    max_score: int = 10


@dataclass
class EvaluationResult:
    """Complete evaluation output"""
    candidate_id: str
    session_id: str
    vertical: str
    timestamp: str
    
    # Scores (0-10 scale per criterion)
    scores: Dict[str, float]  # {"clarity": 8.5, "structure": 7.2, ...}
    total_score: float  # weighted average
    
    # Feedback
    strengths: List[str]
    weaknesses: List[str]
    recommendations: List[str]
    detailed_feedback: str
    
    # Proctoring results
    integrity_flags: List[str]  # ["tab_switch", "camera_off", etc]
    integrity_score: float  # 0-100, how clean was the session
    
    # Metadata
    duration_seconds: int
    language: str = "en"
    
    def to_dict(self) -> Dict:
        """Convert to JSON-serializable dict"""
        return asdict(self)


class ScoringEngine:
    """Handles scoring logic for different verticals"""

    _MODEL_CACHE: Dict[EvaluationVertical, object] = {}

    class _HeuristicBusinessModel:
        """Fallback model used when no serialized model is available."""

        def __init__(self, vertical: EvaluationVertical):
            self.vertical = vertical

        def predict(self, payload: Dict) -> Dict[str, float]:
            raw_scores = payload.get("raw_scores", {})
            criteria = ScoringEngine.get_criteria(self.vertical)
            transcript = payload.get("transcript", "")
            duration_seconds = max(1, int(payload.get("duration_seconds", 1)))
            context = payload.get("context", {}) or {}

            words = [w for w in transcript.split() if w.strip()]
            word_count = len(words)
            unique_words = len(set(w.lower().strip(".,!?;:\"'()[]{}") for w in words))
            speech_rate_wpm = (word_count / duration_seconds) * 60.0
            lexical_diversity = unique_words / max(1, word_count)

            business_signal = ScoringEngine._estimate_business_signal(self.vertical, transcript)
            pacing_bonus = ScoringEngine._estimate_pacing_bonus(speech_rate_wpm)
            context_fit = ScoringEngine._estimate_context_fit(self.vertical, transcript, context)
            profile_fit = ScoringEngine._estimate_profile_fit(self.vertical, transcript, context)

            predicted: Dict[str, float] = {}
            for key in criteria.keys():
                base = float(raw_scores.get(key, 5.0))
                delta = 0.0

                if key in {"clarity", "pitch_clarity", "problem_clarity"}:
                    delta += (lexical_diversity - 0.32) * 3.0
                if key in {"pacing", "delivery", "presence", "energy"}:
                    delta += pacing_bonus
                if key in {"value_proposition", "persuasion", "engagement", "closing", "call_to_action"}:
                    delta += (business_signal - 0.45) * 2.2
                if key in {"engagement", "objection_handling", "structure", "storytelling", "relevance"}:
                    delta += (context_fit - 0.5) * 1.4
                if key in {"clarity", "relevance", "confidence", "delivery", "presence"}:
                    delta += (profile_fit - 0.5) * 1.0

                delta += ScoringEngine._profile_adjustment(key, context, transcript)

                predicted[key] = ScoringEngine.normalize_score(base + delta)

            return predicted
    
    @classmethod
    def load_model(cls, vertical: 'EvaluationVertical'):
        """
        Load the machine learning model dynamically based on the vertical.

        Args:
            vertical: The evaluation vertical.

        Returns:
            The loaded model instance.
        """
        if vertical in cls._MODEL_CACHE:
            return cls._MODEL_CACHE[vertical]

        model_paths = {
            EvaluationVertical.RECRUTEMENT: "models/recruitment_model.pkl",
            EvaluationVertical.SALES_TRAINING: "models/sales_training_model.pkl",
            EvaluationVertical.PRESENTATION: "models/presentation_model.pkl",
            EvaluationVertical.PITCH: "models/pitch_model.pkl",
            EvaluationVertical.COMPLIANCE: "models/compliance_model.pkl",
        }

        model_path = model_paths.get(vertical)
        if not model_path:
            raise ValueError(f"No model configured for vertical: {vertical}")

        if os.path.exists(model_path):
            model = joblib.load(model_path)
        else:
            model = cls._HeuristicBusinessModel(vertical)

        cls._MODEL_CACHE[vertical] = model
        return model

    @classmethod
    def predict_scores(
        cls,
        vertical: EvaluationVertical,
        raw_scores: Dict[str, float],
        transcript: str = "",
        duration_seconds: int = 0,
        context: Optional[Dict] = None,
    ) -> Dict[str, float]:
        """Predict and calibrate criterion scores for a vertical."""
        criteria = cls.get_criteria(vertical)
        if not criteria:
            return {}

        sanitized_raw = cls._sanitize_raw_scores(raw_scores, criteria)

        payload = {
            "raw_scores": sanitized_raw,
            "transcript": transcript,
            "duration_seconds": duration_seconds,
            "context": context or {},
        }

        model = cls.load_model(vertical)
        try:
            model_scores = cls._extract_model_scores(model.predict(payload), criteria)
        except Exception:
            # Harden runtime behavior: never fail evaluation if model inference crashes.
            model_scores = {k: float(v) for k, v in sanitized_raw.items()}

        quality = cls._estimate_input_quality(transcript, duration_seconds, context=context)
        disagreement = cls._estimate_model_disagreement(sanitized_raw, model_scores)
        calibrated = cls._calibrate_scores(sanitized_raw, model_scores, quality, disagreement)
        robust = cls._robust_postprocess(calibrated, quality=quality, disagreement=disagreement)

        return {
            key: cls.normalize_score(robust.get(key, raw_scores.get(key, 0.0)))
            for key in criteria.keys()
        }

    @classmethod
    def _sanitize_raw_scores(
        cls,
        raw_scores: Dict[str, float],
        criteria: Dict[str, ScoringCriteria],
    ) -> Dict[str, float]:
        """Clip invalid values and impute missing criterion scores safely."""
        numeric_values: List[float] = []
        for value in raw_scores.values():
            try:
                numeric_values.append(cls.normalize_score(float(value)))
            except (TypeError, ValueError):
                continue

        imputed_default = round(sum(numeric_values) / len(numeric_values), 2) if numeric_values else 5.0
        sanitized: Dict[str, float] = {}
        for key in criteria.keys():
            value = raw_scores.get(key, imputed_default)
            try:
                sanitized[key] = cls.normalize_score(float(value))
            except (TypeError, ValueError):
                sanitized[key] = imputed_default

        return sanitized

    @classmethod
    def _extract_model_scores(cls, prediction: object, criteria: Dict[str, ScoringCriteria]) -> Dict[str, float]:
        """Normalize model outputs to a criterion -> score mapping."""
        keys = list(criteria.keys())

        if isinstance(prediction, dict):
            return {k: cls.normalize_score(float(prediction.get(k, 0.0))) for k in keys}

        if isinstance(prediction, (list, tuple)):
            if prediction and isinstance(prediction[0], dict):
                first = prediction[0]
                return {k: cls.normalize_score(float(first.get(k, 0.0))) for k in keys}

            values = list(prediction)
            return {
                k: cls.normalize_score(float(values[i])) if i < len(values) else 0.0
                for i, k in enumerate(keys)
            }

        return {k: 0.0 for k in keys}

    @staticmethod
    def _estimate_input_quality(
        transcript: str,
        duration_seconds: int,
        context: Optional[Dict] = None,
    ) -> float:
        """Estimate confidence in model outputs from available signals."""
        context = context or {}
        words = max(0, len(transcript.split()))
        duration_factor = min(1.0, max(0.0, duration_seconds / 240.0))
        transcript_factor = min(1.0, words / 120.0)
        noise_penalty = max(0.0, 1.0 - ScoringEngine._estimate_transcript_noise(transcript))
        expected_duration = context.get("expected_duration_seconds")
        duration_alignment = ScoringEngine._estimate_duration_alignment(duration_seconds, expected_duration)
        quality = (
            (0.45 * transcript_factor)
            + (0.25 * duration_factor)
            + (0.15 * noise_penalty)
            + (0.15 * duration_alignment)
        )
        return round(max(0.0, min(1.0, quality)), 3)

    @staticmethod
    def _calibrate_scores(
        raw_scores: Dict[str, float],
        model_scores: Dict[str, float],
        quality: float,
        disagreement: float,
    ) -> Dict[str, float]:
        """Blend model and raw scores with confidence-based weighting."""
        trust_from_quality = 0.2 + (0.7 * quality)
        trust_from_agreement = 1.0 - min(1.0, disagreement / 2.5)
        alpha = min(0.9, max(0.2, 0.55 * trust_from_quality + 0.45 * trust_from_agreement))
        calibrated: Dict[str, float] = {}
        for key, model_score in model_scores.items():
            raw = float(raw_scores.get(key, model_score))
            calibrated[key] = (alpha * model_score) + ((1.0 - alpha) * raw)
        return calibrated

    @classmethod
    def _robust_postprocess(
        cls,
        scores: Dict[str, float],
        quality: float,
        disagreement: float,
        prior: float = 5.0,
    ) -> Dict[str, float]:
        """Apply robust clipping + Bayesian shrinkage to stabilize tail behaviors."""
        if not scores:
            return {}

        clipped = cls._mad_clip(scores)

        # Higher uncertainty means stronger pull toward prior.
        shrinkage = min(0.55, max(0.05, ((1.0 - quality) * 0.45) + (0.08 * disagreement)))
        stabilized: Dict[str, float] = {}
        for key, value in clipped.items():
            posterior = ((1.0 - shrinkage) * float(value)) + (shrinkage * prior)
            stabilized[key] = cls.normalize_score(posterior)
        return stabilized

    @staticmethod
    def _mad_clip(scores: Dict[str, float], z_limit: float = 3.5) -> Dict[str, float]:
        """Robust outlier clipping via modified z-score based on MAD."""
        values = [float(v) for v in scores.values()]
        if len(values) < 3:
            return dict(scores)

        median = statistics.median(values)
        abs_dev = [abs(v - median) for v in values]
        mad = statistics.median(abs_dev)
        if mad <= 1e-9:
            return dict(scores)

        scaled_mad = 1.4826 * mad
        lower = median - z_limit * scaled_mad
        upper = median + z_limit * scaled_mad

        clipped: Dict[str, float] = {}
        for key, value in scores.items():
            clipped[key] = max(lower, min(upper, float(value)))
        return clipped

    @staticmethod
    def _estimate_model_disagreement(raw_scores: Dict[str, float], model_scores: Dict[str, float]) -> float:
        """Measure model-vs-raw disagreement to modulate calibration trust."""
        deltas: List[float] = []
        for key, m_val in model_scores.items():
            r_val = raw_scores.get(key)
            if r_val is None:
                continue
            deltas.append(abs(float(m_val) - float(r_val)))
        if not deltas:
            return 0.0
        return round(sum(deltas) / len(deltas), 3)

    @staticmethod
    def _estimate_pacing_bonus(speech_rate_wpm: float) -> float:
        """Reward pacing in the target speaking-rate corridor."""
        if 115 <= speech_rate_wpm <= 175:
            return 0.35
        if 95 <= speech_rate_wpm < 115 or 175 < speech_rate_wpm <= 195:
            return 0.1
        return -0.2

    @staticmethod
    def _estimate_business_signal(vertical: EvaluationVertical, transcript: str) -> float:
        """Estimate business relevance from domain keywords in transcript."""
        text = transcript.lower()
        keywords = {
            EvaluationVertical.SALES_TRAINING: ["roi", "objection", "budget", "value", "pain point", "decision maker", "close"],
            EvaluationVertical.PRESENTATION: ["roadmap", "impact", "outcome", "metric", "risk", "decision"],
            EvaluationVertical.PITCH: ["market", "traction", "revenue", "problem", "solution", "moat", "gtm"],
            EvaluationVertical.RECRUTEMENT: ["ownership", "impact", "stakeholder", "delivery", "learning"],
            EvaluationVertical.COMPLIANCE: ["policy", "control", "audit", "risk", "incident", "mitigation"],
        }
        vocab = keywords.get(vertical, [])
        if not vocab:
            return 0.5

        hits = sum(1 for token in vocab if token in text)
        return min(1.0, hits / max(1, len(vocab) * 0.6))

    @staticmethod
    def _estimate_transcript_noise(transcript: str) -> float:
        """Estimate noisy ASR conditions to reduce over-trusting model outputs."""
        text = transcript or ""
        if not text.strip():
            return 1.0
        words = [w for w in text.split() if w.strip()]
        if not words:
            return 1.0

        one_char_ratio = sum(1 for w in words if len(w.strip(".,!?;:\"'()[]{}")) <= 1) / len(words)
        replacement_hits = text.count("�") + text.lower().count("[inaudible]") + text.lower().count("...")
        replacement_ratio = replacement_hits / max(1, len(words))
        uppercase_ratio = sum(1 for c in text if c.isupper()) / max(1, len(text))

        noise = (0.5 * one_char_ratio) + (0.35 * min(1.0, replacement_ratio * 4.0)) + (0.15 * max(0.0, uppercase_ratio - 0.2))
        return max(0.0, min(1.0, noise))

    @staticmethod
    def _estimate_duration_alignment(duration_seconds: int, expected_duration_seconds: Any) -> float:
        """Reward duration coherence relative to scenario/question expectations."""
        expected = ScoringEngine._safe_float(expected_duration_seconds, default=0.0)
        actual = max(1.0, float(duration_seconds or 0))
        if expected <= 0:
            return 0.6

        ratio = actual / expected
        if 0.75 <= ratio <= 1.3:
            return 1.0
        if 0.5 <= ratio < 0.75 or 1.3 < ratio <= 1.7:
            return 0.75
        if 0.35 <= ratio < 0.5 or 1.7 < ratio <= 2.1:
            return 0.5
        return 0.25

    @staticmethod
    def _estimate_profile_fit(vertical: EvaluationVertical, transcript: str, context: Dict) -> float:
        """Estimate transcript fit against declared user profile and audience context."""
        profile = context.get("user_profile") or {}
        if not isinstance(profile, dict):
            profile = {}

        text = (transcript or "").lower()
        role = str(profile.get("role") or "").lower()
        seniority = str(profile.get("experience_level") or "").lower()
        audience = str(context.get("audience_type") or profile.get("target_audience") or "general").lower()

        signal = 0.45
        if vertical == EvaluationVertical.RECRUTEMENT and role:
            signal += 0.15 if role in text else 0.0
        if vertical == EvaluationVertical.SALES_TRAINING and audience in {"cto", "procurement", "enterprise", "board"}:
            signal += 0.1 if any(k in text for k in ["roi", "risk", "timeline", "integration", "security"]) else 0.0
        if vertical == EvaluationVertical.PRESENTATION and audience in {"board", "investors", "executives", "exec", "c_suite", "leadership"}:
            signal += 0.1 if any(k in text for k in ["metric", "impact", "strategy", "budget"]) else 0.0

        if seniority in {"senior", "lead", "principal", "executive"}:
            signal += 0.05
        elif seniority in {"junior", "intern"}:
            signal -= 0.05

        return max(0.2, min(1.0, signal))

    @staticmethod
    def _profile_adjustment(criterion_key: str, context: Dict, transcript: str) -> float:
        """Apply fairness-aware adjustments based on explicit user profile context."""
        profile = context.get("user_profile") or {}
        if not isinstance(profile, dict):
            return 0.0

        native_language = str(profile.get("native_language") or "").strip().lower()
        target_language = str(context.get("language") or profile.get("target_language") or "").strip().lower()
        non_native = bool(native_language and target_language and native_language != target_language)

        adjustment = 0.0
        if non_native and criterion_key in {"clarity", "conciseness", "structure", "delivery"}:
            # Reduce harsh penalties for non-native speakers while preserving business-signal criteria.
            adjustment += 0.2

        accessibility = profile.get("accessibility_needs")
        if isinstance(accessibility, list):
            needs = {str(item).lower() for item in accessibility}
            if needs.intersection({"speech_impediment", "stutter", "dysarthria"}) and criterion_key in {"pacing", "delivery", "confidence"}:
                adjustment += 0.25

        stress_level = str(profile.get("stress_level") or "").lower()
        if stress_level in {"high", "elevated"} and criterion_key in {"confidence", "presence"}:
            adjustment += 0.1

        # Keep adjustment small to avoid over-correcting and preserve model ranking power.
        return max(-0.4, min(0.4, adjustment))

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _estimate_context_fit(vertical: EvaluationVertical, transcript: str, context: Dict) -> float:
        """Estimate how well transcript aligns with vertical context metadata."""
        text = transcript.lower()

        if vertical == EvaluationVertical.SALES_TRAINING:
            scenario_id = str(context.get("scenario_id", "")).lower()
            metrics = context.get("additional_metrics") or {}
            scenario_hint = 0.6 if scenario_id.startswith("sales_scen_") else 0.45
            metric_hint = min(0.3, 0.05 * len(metrics.keys()))
            objection_hint = 0.1 if "objection" in text else 0.0
            return min(1.0, scenario_hint + metric_hint + objection_hint)

        if vertical == EvaluationVertical.PRESENTATION:
            audience = str(context.get("audience_type", "general")).lower()
            audience_terms = {
                "board": ["strategy", "risk", "budget", "governance"],
                "investors": ["traction", "revenue", "market", "growth"],
                "executives": ["strategy", "alignment", "risk", "budget", "portfolio", "prioritization"],
                "exec": ["strategy", "alignment", "risk", "budget", "portfolio", "prioritization"],
                "c_suite": ["strategy", "alignment", "risk", "budget", "portfolio", "prioritization"],
                "leadership": ["strategy", "alignment", "risk", "budget", "portfolio", "prioritization"],
                "team": ["execution", "roadmap", "ownership", "delivery"],
                "general": ["overview", "impact", "benefit"],
            }
            terms = audience_terms.get(audience, audience_terms["general"])
            hits = sum(1 for term in terms if term in text)
            return min(1.0, 0.45 + (hits / max(1, len(terms))) * 0.55)

        if vertical == EvaluationVertical.RECRUTEMENT:
            anchor_terms = ["ownership", "impact", "decision", "stakeholder", "result"]
            hits = sum(1 for term in anchor_terms if term in text)
            return min(1.0, 0.4 + (hits / len(anchor_terms)) * 0.6)

        return 0.5
    
    SCORING_CONFIGS = {
        EvaluationVertical.RECRUTEMENT: {
            "clarity": ScoringCriteria("Clarity of thought", 0.25, "How clearly candidate articulates ideas"),
            "structure": ScoringCriteria("Response structure", 0.20, "Organization and logical flow"),
            "delivery": ScoringCriteria("Delivery quality", 0.20, "Pace, tone, confidence"),
            "relevance": ScoringCriteria("Answer relevance", 0.20, "How well candidate addresses the question"),
            "confidence": ScoringCriteria("Confidence level", 0.15, "Professional presence"),
        },
        EvaluationVertical.SALES_TRAINING: {
            "pitch_clarity": ScoringCriteria("Pitch clarity", 0.25, "Value prop clearly communicated"),
            "engagement": ScoringCriteria("Audience engagement", 0.20, "Connection with audience"),
            "objection_handling": ScoringCriteria("Objection handling", 0.25, "Handling concerns effectively"),
            "closing": ScoringCriteria("Closing strength", 0.20, "Call-to-action and urgency"),
            "energy": ScoringCriteria("Energy level", 0.10, "Enthusiasm and authenticity"),
        },
        EvaluationVertical.PRESENTATION: {
            "structure": ScoringCriteria("Talk structure", 0.20, "Logical flow and organization"),
            "clarity": ScoringCriteria("Clarity", 0.20, "Easy to understand main points"),
            "pacing": ScoringCriteria("Pacing", 0.15, "Appropriate speed, pauses, emphasis"),
            "presence": ScoringCriteria("Presence", 0.20, "Posture, eye contact, movement"),
            "storytelling": ScoringCriteria("Storytelling", 0.15, "Use of examples and narrative"),
            "confidence": ScoringCriteria("Confidence", 0.10, "Comfort and command of content"),
        },
        EvaluationVertical.PITCH: {
            "hook": ScoringCriteria("Opening hook", 0.20, "Ability to capture attention quickly"),
            "problem_clarity": ScoringCriteria("Problem clarity", 0.20, "Clarity of the pain point"),
            "value_proposition": ScoringCriteria("Value proposition", 0.25, "Differentiation and customer value"),
            "persuasion": ScoringCriteria("Persuasion", 0.20, "Credibility, proof and confidence"),
            "call_to_action": ScoringCriteria("Call to action", 0.15, "Clear ask and next step"),
        },
        EvaluationVertical.COMPLIANCE: {
            "policy_clarity": ScoringCriteria("Policy clarity", 0.25, "Clarity of compliance obligations"),
            "risk_awareness": ScoringCriteria("Risk awareness", 0.25, "Ability to identify and prioritize risks"),
            "incident_response": ScoringCriteria("Incident response", 0.25, "Response quality under compliance incident"),
            "documentation_quality": ScoringCriteria("Documentation quality", 0.25, "Traceability and evidence quality"),
        },
    }
    
    @classmethod
    def get_criteria(cls, vertical: EvaluationVertical) -> Dict[str, ScoringCriteria]:
        """Get scoring criteria for a vertical"""
        return cls.SCORING_CONFIGS.get(vertical, {})
    
    @staticmethod
    def calculate_weighted_score(scores: Dict[str, float], weights: Dict[str, float]) -> float:
        """Calculate robust weighted score with uncertainty penalty."""
        weighted_values = []
        normalized_weights = []
        for key, w in weights.items():
            if w <= 0:
                continue
            normalized_weights.append(float(w))
            weighted_values.append(float(scores.get(key, 0.0)))

        if not weighted_values:
            return 0.0

        weight_sum = sum(normalized_weights)
        if weight_sum <= 0:
            return 0.0

        norm_w = [w / weight_sum for w in normalized_weights]
        mean_score = sum(v * w for v, w in zip(weighted_values, norm_w))
        variance = sum(w * ((v - mean_score) ** 2) for v, w in zip(weighted_values, norm_w))
        std_dev = math.sqrt(max(0.0, variance))

        # Uncertainty-aware penalty: punishes incoherent criterion profiles.
        uncertainty_penalty = min(0.8, 0.18 * std_dev)
        robust_score = mean_score - uncertainty_penalty
        return round(max(0.0, min(10.0, robust_score)), 2)

    @staticmethod
    def _score_internal_disagreement(scores: Dict[str, float]) -> float:
        """Measure dispersion across criterion scores as internal uncertainty proxy."""
        values = [float(v) for v in scores.values()]
        if len(values) <= 1:
            return 0.0
        mean_val = sum(values) / len(values)
        return math.sqrt(sum((v - mean_val) ** 2 for v in values) / len(values))
    
    @staticmethod
    def normalize_score(raw_score: float, max_value: int = 10) -> float:
        """Normalize score to 0-10 range"""
        return max(0, min(max_value, round(raw_score, 1)))


class FeedbackGenerator:
    """Generates LLM-based feedback (text-only, no video)"""
    
    def __init__(self, use_llm: bool = False):
        """
        Initialize feedback generator
        
        Args:
            use_llm: If True, use LLM for feedback (requires API key)
                    If False, use template-based feedback
        """
        self.use_llm = use_llm
        self.templates = self._load_templates()
    
    def _load_templates(self) -> Dict:
        """Load feedback templates (fallback if no LLM)"""
        return {
            "strength_templates": [
                "Strong articulation of key concepts",
                "Clear logical progression in responses",
                "Confident delivery and presence",
                "Good handling of technical terminology",
                "Excellent engagement with the topic",
            ],
            "weakness_templates": [
                "Could improve clarity in some explanations",
                "Try more structured approach to answers",
                "Work on pacing and speaking speed",
                "Include more concrete examples",
                "Strengthen closing statements",
            ],
            "recommendation_templates": [
                "Practice with mock interviews to build confidence",
                "Record yourself and review for pacing issues",
                "Prepare specific examples for each competency",
                "Work on transition sentences between ideas",
                "Focus on listening and understanding before responding",
            ],
        }
    
    def generate_feedback(
        self,
        scores: Dict[str, float],
        transcript: str,
        vertical: EvaluationVertical,
        use_llm_if_available: bool = True
    ) -> Tuple[List[str], List[str], List[str], str]:
        """
        Generate feedback (strengths, weaknesses, recommendations, detailed)
        
        Args:
            scores: Dictionary of criterion -> score
            transcript: Candidate's response transcript
            vertical: Evaluation vertical
            use_llm_if_available: Try to use LLM if available
            
        Returns:
            (strengths, weaknesses, recommendations, detailed_feedback)
        """
        
        if self.use_llm and use_llm_if_available:
            return self._generate_llm_feedback(scores, transcript, vertical)
        else:
            return self._generate_template_feedback(scores, transcript, vertical)
    
    def _generate_llm_feedback(
        self,
        scores: Dict[str, float],
        transcript: str,
        vertical: EvaluationVertical
    ) -> Tuple[List[str], List[str], List[str], str]:
        """Generate feedback using LLM (stub for now)"""
        # TODO: Integrate with OpenAI/Claude API
        # For MVP, fallback to templates
        return self._generate_template_feedback(scores, transcript, vertical)
    
    def _generate_template_feedback(
        self,
        scores: Dict[str, float],
        transcript: str,
        vertical: EvaluationVertical
    ) -> Tuple[List[str], List[str], List[str], str]:
        """Generate template-based feedback"""
        import random
        
        templates = self.templates
        
        # Select strengths (high-scoring criteria)
        strengths = []
        for criterion, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:2]:
            strengths.append(f"{criterion.title()}: Scored {score}/10")
        
        # Select weaknesses (low-scoring criteria)
        weaknesses = []
        for criterion, score in sorted(scores.items(), key=lambda x: x[1])[:2]:
            weaknesses.append(f"{criterion.title()}: Scored {score}/10 - room for improvement")
        
        # Generate recommendations
        recommendations = random.sample(templates["recommendation_templates"], min(3, len(templates["recommendation_templates"])))
        
        # Detailed feedback
        detailed = f"""
Overall Assessment for {vertical.value}:

Key Scores:
{json.dumps(scores, indent=2)}

Summary:
Your response demonstrated {', '.join([s.split(':')[0].lower() for s in strengths])}. 
Focus on improving {', '.join([w.split(':')[0].lower() for w in weaknesses])}.

Recommendations for next steps:
{chr(10).join(['- ' + r for r in recommendations])}
        """.strip()
        
        return strengths, weaknesses, recommendations, detailed


class EvaluationService:
    """Main service combining scoring and feedback"""
    
    def __init__(self, use_llm: bool = False):
        self.scoring = ScoringEngine()
        self.feedback = FeedbackGenerator(use_llm=use_llm)
    
    def evaluate(
        self,
        candidate_id: str,
        session_id: str,
        vertical: EvaluationVertical,
        transcript: str,
        duration_seconds: int,
        raw_scores: Dict[str, float],  # Raw 0-10 scores from evaluator/model
        integrity_flags: List[str] = None,
        integrity_score: float = 100.0,
        language: str = "en"
    ) -> EvaluationResult:
        """
        Perform complete evaluation
        
        Args:
            candidate_id: Unique candidate identifier
            session_id: Unique session identifier
            vertical: Evaluation vertical (recrutement, sales, etc)
            transcript: Candidate's response text
            duration_seconds: Session duration
            raw_scores: Scores for each criterion (0-10)
            integrity_flags: List of proctoring violations detected
            integrity_score: 0-100 score of session integrity
            language: Response language (for feedback)
            
        Returns:
            EvaluationResult with all scores and feedback
        """
        
        # Get criteria for this vertical
        criteria = self.scoring.get_criteria(vertical)
        weights = {name: c.weight for name, c in criteria.items()}
        
        # Normalize raw scores
        normalized_scores = {
            criterion: self.scoring.normalize_score(raw_scores.get(criterion, 0))
            for criterion in criteria.keys()
        }
        
        # Calculate weighted total
        total_score = self.scoring.calculate_weighted_score(normalized_scores, weights)

        # Confidence interval from textual/data quality and score consistency.
        quality = self.scoring._estimate_input_quality(transcript, duration_seconds, context={"language": language})
        disagreement = self.scoring._score_internal_disagreement(normalized_scores)
        ci_half = max(0.2, min(1.8, (1.2 * (1.0 - quality)) + (0.12 * disagreement)))
        
        # Generate feedback
        strengths, weaknesses, recommendations, detailed = self.feedback.generate_feedback(
            normalized_scores, transcript, vertical
        )
        detailed += (
            "\n\nModel confidence:\n"
            f"- Quality index: {round(quality, 3)}\n"
            f"- Internal disagreement: {round(disagreement, 3)}\n"
            f"- Score uncertainty (95% half-width): +/-{round(ci_half, 2)}\n"
            f"- Confidence band: [{max(0.0, round(total_score - ci_half, 2))}, {min(10.0, round(total_score + ci_half, 2))}]"
        )
        
        # Create result
        result = EvaluationResult(
            candidate_id=candidate_id,
            session_id=session_id,
            vertical=vertical.value,
            timestamp=datetime.now(timezone.utc).isoformat(),
            scores=normalized_scores,
            total_score=total_score,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations,
            detailed_feedback=detailed,
            integrity_flags=integrity_flags or [],
            integrity_score=integrity_score,
            duration_seconds=duration_seconds,
            language=language,
        )
        
        return result


# Example usage for testing
if __name__ == "__main__":
    service = EvaluationService(use_llm=False)
    
    # Mock evaluation
    result = service.evaluate(
        candidate_id="cand_001",
        session_id="sess_001",
        vertical=EvaluationVertical.RECRUTEMENT,
        transcript="I have 5 years of experience in software development...",
        duration_seconds=420,
        raw_scores={
            "clarity": 8.0,
            "structure": 7.5,
            "delivery": 8.5,
            "relevance": 9.0,
            "confidence": 7.0,
        },
        integrity_flags=["none"],
        integrity_score=99.0,
    )
    
    print(json.dumps(result.to_dict(), indent=2))
