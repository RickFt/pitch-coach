"""
Sales Training Vertical for AI Evaluation Platform

Handles:
- Sales pitch/call evaluation
- Multi-language support (EN, FR, ES, DE, etc)
- Coaching feedback (delivery, structure, objections, energy)
- Multi-client question sets
"""

import json
import uuid
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum

from src.evaluation.evaluation_engine import (
    EvaluationService,
    EvaluationVertical,
    EvaluationResult,
    ScoringEngine,
)


class SalesEvaluationVertical(Enum):
    """Sales evaluation sub-types"""
    COLD_CALL = "cold_call"
    PRODUCT_PITCH = "product_pitch"
    OBJECTION_HANDLING = "objection_handling"
    DISCOVERY_CALL = "discovery_call"


@dataclass
class SalesTrainingScenario:
    """Sales training scenario"""
    scenario_id: str
    title: str
    description: str
    sub_type: str  # cold_call, product_pitch, etc
    client_context: str  # "You're selling SaaS to a Fortune 500 CTO"
    language: str = "en"
    duration_target_seconds: int = 300


@dataclass
class SalesPerformanceMetrics:
    """Additional metrics specific to sales"""
    value_prop_clarity: float
    objection_handling_quality: float
    urgency_created: float
    customer_focus: float
    closing_strength: float


class SalesTrainingEvaluator:
    """Handles evaluation for sales vertical"""
    
    def __init__(self, use_llm: bool = False):
        self.eval_service = EvaluationService(use_llm=use_llm)
        self.model = ScoringEngine.load_model(EvaluationVertical.SALES_TRAINING)
        self.scenarios: Dict[str, SalesTrainingScenario] = {}
        self.shortlist_threshold = 7.0
    
    def create_scenario(
        self,
        title: str,
        description: str,
        client_context: str,
        sub_type: str = "product_pitch",
        language: str = "en",
    ) -> SalesTrainingScenario:
        """Create a sales training scenario"""
        scenario = SalesTrainingScenario(
            scenario_id=f"sales_scen_{uuid.uuid4().hex[:8]}",
            title=title,
            description=description,
            sub_type=sub_type,
            client_context=client_context,
            language=language,
        )
        self.scenarios[scenario.scenario_id] = scenario
        return scenario
    
    def evaluate_sales_pitch(
        self,
        candidate_id: str,
        session_id: str,
        scenario_id: str,
        transcript: str,
        duration_seconds: int,
        raw_scores: Dict[str, float],
        additional_metrics: Dict[str, float] = None,
        user_profile: Optional[Dict[str, object]] = None,
    ) -> EvaluationResult:
        """
        Evaluate a sales pitch/call using the ML model with advanced metrics.
        
        Args:
            candidate_id: Rep/trainer ID
            session_id: Call session ID
            scenario_id: Sales scenario ID
            transcript: Call transcript
            duration_seconds: Call duration
            raw_scores: Scores for each criterion (0-10)
            additional_metrics: Sales-specific metrics (value prop, objections, etc)
            user_profile: Optional user profile information
            
        Returns:
            EvaluationResult with coaching feedback
        """
        # Predict with context-aware ML pipeline + calibration
        scenario = self.scenarios.get(scenario_id)
        scenario_language = scenario.language if scenario else "en"
        expected_duration_seconds = scenario.duration_target_seconds if scenario else 300

        validated_scores = ScoringEngine.predict_scores(
            vertical=EvaluationVertical.SALES_TRAINING,
            raw_scores=raw_scores,
            transcript=transcript,
            duration_seconds=duration_seconds,
            context={
                "scenario_id": scenario_id,
                "scenario_sub_type": scenario.sub_type if scenario else "product_pitch",
                "language": scenario_language,
                "expected_duration_seconds": expected_duration_seconds,
                "additional_metrics": additional_metrics or {},
                "user_profile": user_profile or {},
            },
        )

        result = self.eval_service.evaluate(
            candidate_id=candidate_id,
            session_id=session_id,
            vertical=EvaluationVertical.SALES_TRAINING,
            transcript=transcript,
            duration_seconds=duration_seconds,
            raw_scores=validated_scores,
            integrity_flags=[],  # Proctoring less critical for async training
            integrity_score=100.0,
        )
        
        # Enhance with sales-specific insights
        if scenario:
            result.detailed_feedback += f"\n\nScenario: {scenario.title}\nContext: {scenario.client_context}"
        
        if additional_metrics:
            result.detailed_feedback += f"\n\nAdditional Metrics:\n{json.dumps(additional_metrics, indent=2)}"

        # Add advanced recommendations
        if validated_scores.get("engagement", 5) < 6:
            result.recommendations.append("Improve audience engagement: Use open-ended questions and active listening.")
        
        if validated_scores.get("closing", 5) < 7:
            result.recommendations.append("Strengthen closing: End with a clear and compelling call-to-action.")

        return result


class PresentationCoachingEvaluator:
    """Handles evaluation for presentation/communication vertical"""
    
    def __init__(self, use_llm: bool = False):
        self.eval_service = EvaluationService(use_llm=use_llm)
        self.model = ScoringEngine.load_model(EvaluationVertical.PRESENTATION)
        self.shortlist_threshold = 7.0
    
    @dataclass
    class PresentationMetrics:
        """Presentation-specific metrics"""
        posture_score: float
        eye_contact: float
        gesture_effectiveness: float
        vocal_variety: float
        pacing: float
        confidence_level: float
    
    def evaluate_presentation(
        self,
        candidate_id: str,
        session_id: str,
        title: str,
        transcript: str,
        duration_seconds: int,
        raw_scores: Dict[str, float],
        audience_type: str = "general",  # general, board, executives, investors, team
        language: str = "en",
        user_profile: Optional[Dict[str, object]] = None,
    ) -> EvaluationResult:
        """
        Evaluate a presentation using the ML model with advanced metrics.
        """
        validated_scores = ScoringEngine.predict_scores(
            vertical=EvaluationVertical.PRESENTATION,
            raw_scores=raw_scores,
            transcript=transcript,
            duration_seconds=duration_seconds,
            context={
                "title": title,
                "audience_type": audience_type,
                "language": language,
                "expected_duration_seconds": max(180, min(1800, duration_seconds or 0)) or 600,
                "user_profile": user_profile or {},
            },
        )

        result = self.eval_service.evaluate(
            candidate_id=candidate_id,
            session_id=session_id,
            vertical=EvaluationVertical.PRESENTATION,
            transcript=transcript,
            duration_seconds=duration_seconds,
            raw_scores=validated_scores,
            language=language,
        )
        
        result.detailed_feedback += f"\n\nPresentation: {title}\nAudience: {audience_type}\n"
        
        if validated_scores.get("vocal_variety", 5) < 6:
            result.recommendations.append("Enhance vocal variety: Use changes in tone, pitch, and volume to emphasize key points.")
        
        if validated_scores.get("confidence_level", 5) < 7:
            result.recommendations.append("Boost confidence: Practice in front of a mirror or record yourself to refine delivery.")
        
        return result


class PitchTrainingEvaluator:
    """Handles evaluation for pitch-specific coaching"""

    def __init__(self, use_llm: bool = False):
        self.eval_service = EvaluationService(use_llm=use_llm)
        self.model = ScoringEngine.load_model(EvaluationVertical.PITCH)

    def evaluate_pitch(
        self,
        candidate_id: str,
        session_id: str,
        title: str,
        transcript: str,
        duration_seconds: int,
        raw_scores: Dict[str, float],
        audience_type: str = "general",  # investors, clients, jury, general
        language: str = "en",
        user_profile: Optional[Dict[str, object]] = None,
    ) -> EvaluationResult:
        """
        Evaluate a pitch using the ML model with advanced metrics.
        """
        validated_scores = ScoringEngine.predict_scores(
            vertical=EvaluationVertical.PITCH,
            raw_scores=raw_scores,
            transcript=transcript,
            duration_seconds=duration_seconds,
            context={
                "title": title,
                "audience_type": audience_type,
                "language": language,
                "expected_duration_seconds": max(120, min(900, duration_seconds or 0)) or 240,
                "user_profile": user_profile or {},
            },
        )

        result = self.eval_service.evaluate(
            candidate_id=candidate_id,
            session_id=session_id,
            vertical=EvaluationVertical.PITCH,
            transcript=transcript,
            duration_seconds=duration_seconds,
            raw_scores=validated_scores,
            language=language,
        )
        
        result.detailed_feedback += f"\n\nPitch: {title}\nAudience: {audience_type}\n"
        
        if validated_scores.get("problem_clarity", 5) < 6:
            result.recommendations.append("Clarify the problem: Clearly articulate the pain point and its impact.")
        
        if validated_scores.get("call_to_action", 5) < 7:
            result.recommendations.append("Strengthen the call-to-action: Make the next steps clear and compelling.")
        
        return result


class MultiLanguageSupport:
    """Multi-language feedback translation"""
    
    SUPPORTED_LANGUAGES = ["en", "fr", "es", "de", "it", "ja", "zh"]
    
    TRANSLATIONS = {
        # English translations
        "en": {
            "clarity": "Clarity",
            "structure": "Structure",
            "delivery": "Delivery",
            "confidence": "Confidence",
            "relevance": "Relevance",
            "pitch_clarity": "Pitch Clarity",
            "engagement": "Engagement",
            "objection_handling": "Objection Handling",
            "closing": "Closing Strength",
            "energy": "Energy Level",
            "hook": "Opening Hook",
            "problem_clarity": "Problem Clarity",
            "value_proposition": "Value Proposition",
            "persuasion": "Persuasion",
            "call_to_action": "Call to Action",
            "strengths": "Strengths",
            "weaknesses": "Areas for Improvement",
            "recommendations": "Recommendations",
            "overall_score": "Overall Score",
            "next_step": "Next Step",
            "shortlist": "Recommended for next round",
            "interview": "Interview",
        },
        # French translations
        "fr": {
            "clarity": "Clarté",
            "structure": "Structure",
            "delivery": "Présentation",
            "confidence": "Confiance",
            "relevance": "Pertinence",
            "pitch_clarity": "Clarté du pitch",
            "engagement": "Engagement",
            "objection_handling": "Gestion des objections",
            "closing": "Force de la conclusion",
            "energy": "Énergie",
            "hook": "Accroche d'ouverture",
            "problem_clarity": "Clarté du problème",
            "value_proposition": "Proposition de valeur",
            "persuasion": "Persuasion",
            "call_to_action": "Appel à l'action",
            "strengths": "Forces",
            "weaknesses": "Domaines d'amélioration",
            "recommendations": "Recommandations",
            "overall_score": "Score global",
            "next_step": "Prochaine étape",
            "shortlist": "Recommandé pour la prochaine étape",
            "interview": "Entretien",
        },
        # Spanish translations
        "es": {
            "clarity": "Claridad",
            "structure": "Estructura",
            "delivery": "Presentación",
            "confidence": "Confianza",
            "relevance": "Relevancia",
            "pitch_clarity": "Claridad del pitch",
            "engagement": "Compromiso",
            "objection_handling": "Manejo de objeciones",
            "closing": "Fortaleza del cierre",
            "energy": "Energía",
            "hook": "Gancho inicial",
            "problem_clarity": "Claridad del problema",
            "value_proposition": "Propuesta de valor",
            "persuasion": "Persuasión",
            "call_to_action": "Llamado a la acción",
            "strengths": "Fortalezas",
            "weaknesses": "Áreas de mejora",
            "recommendations": "Recomendaciones",
            "overall_score": "Puntuación general",
            "next_step": "Siguiente paso",
            "shortlist": "Recomendado para la siguiente ronda",
            "interview": "Entrevista",
        },
        # German translations
        "de": {
            "clarity": "Klarheit",
            "structure": "Struktur",
            "delivery": "Präsentation",
            "confidence": "Selbstvertrauen",
            "relevance": "Relevanz",
            "pitch_clarity": "Pitch-Klarheit",
            "engagement": "Engagement",
            "objection_handling": "Einwandbehandlung",
            "closing": "Abschlussstärke",
            "energy": "Energie",
            "hook": "Einstiegshaken",
            "problem_clarity": "Problemklarheit",
            "value_proposition": "Wertversprechen",
            "persuasion": "Überzeugungskraft",
            "call_to_action": "Handlungsaufforderung",
            "strengths": "Stärken",
            "weaknesses": "Verbesserungsbereiche",
            "recommendations": "Empfehlungen",
            "overall_score": "Gesamtpunktzahl",
            "next_step": "Nächster Schritt",
            "shortlist": "Für nächste Runde empfohlen",
            "interview": "Vorstellungsgespräch",
        },
    }
    
    @classmethod
    def translate(cls, key: str, language: str = "en") -> str:
        """Translate a key to target language"""
        if language not in cls.TRANSLATIONS:
            language = "en"  # Fallback to English
        
        return cls.TRANSLATIONS[language].get(key, key)
    
    @classmethod
    def translate_result(
        cls,
        result: EvaluationResult,
        target_language: str = "en"
    ) -> Dict:
        """Translate entire evaluation result to target language"""
        
        if target_language not in cls.TRANSLATIONS:
            target_language = "en"
        
        overall_score_key = cls.translate("overall_score", target_language)
        strengths_key = cls.translate("strengths", target_language)
        weaknesses_key = cls.translate("weaknesses", target_language)
        recommendations_key = cls.translate("recommendations", target_language)
        next_step_key = cls.translate("next_step", target_language)
        interview_key = cls.translate("interview", target_language)
        
        translated = {
            "candidate_id": result.candidate_id,
            "vertical": result.vertical,
            overall_score_key: result.total_score,
            "scores": {
                cls.translate(criterion, target_language): score
                for criterion, score in result.scores.items()
            },
            strengths_key: result.strengths,
            weaknesses_key: result.weaknesses,
            recommendations_key: result.recommendations,
            "feedback": result.detailed_feedback,
            next_step_key: interview_key if result.total_score >= 7.0 else "Review",
        }
        
        return translated


# Example usage
if __name__ == "__main__":
    # Sales Training Example
    print("=== SALES TRAINING EXAMPLE ===")
    sales_eval = SalesTrainingEvaluator(use_llm=False)
    
    scenario = sales_eval.create_scenario(
        title="Cold Call to CTO",
        description="You're a SaaS sales rep calling a CTO",
        client_context="Enterprise cloud infrastructure provider",
        sub_type="cold_call",
        language="en",
    )
    
    result = sales_eval.evaluate_sales_pitch(
        candidate_id="rep_001",
        session_id="call_001",
        scenario_id=scenario.scenario_id,
        transcript="Hi Sarah, I hope you're doing well. I came across your company...",
        duration_seconds=420,
        raw_scores={
            "pitch_clarity": 8.0,
            "engagement": 7.5,
            "objection_handling": 8.5,
            "closing": 7.0,
            "energy": 8.0,
        },
    )
    
    print(f"Sales pitch evaluation: {result.total_score}/10")
    
    # Presentation Coaching Example
    print("\n=== PRESENTATION COACHING EXAMPLE ===")
    pres_eval = PresentationCoachingEvaluator(use_llm=False)
    
    result = pres_eval.evaluate_presentation(
        candidate_id="exec_001",
        session_id="pres_001",
        title="Q2 Board Presentation",
        transcript="Good morning board members, today I'm presenting our strategic roadmap...",
        duration_seconds=900,
        raw_scores={
            "structure": 8.5,
            "clarity": 8.0,
            "pacing": 7.5,
            "presence": 8.5,
            "storytelling": 8.0,
            "confidence": 9.0,
        },
        audience_type="board",
    )
    
    print(f"Presentation evaluation: {result.total_score}/10")
    
    # Multi-language Example
    print("\n=== MULTI-LANGUAGE TRANSLATION ===")
    translated_en = MultiLanguageSupport.translate_result(result, "en")
    translated_fr = MultiLanguageSupport.translate_result(result, "fr")
    translated_es = MultiLanguageSupport.translate_result(result, "es")
    
    print("English:", translated_en["overall_score"])
    print("French:", translated_fr["Clarté"])
    print("Spanish:", translated_es["overall_score"])
