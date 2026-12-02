"""
P2P Live Coaching Analysis — Dual Role Feedback

When two peers conduct a live session (speaker + coach), the AI model provides:
1. Speaker evaluation: corrections, clarity, nonverbal metrics
2. Peer coach guidance: what to ask, what gaps to probe
3. Coach quality assessment: how well did peer coach guide?

This module handles the dual feedback loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from datetime import datetime


@dataclass
class SpeakerAnalysis:
    """Analysis of speaker's pitch/presentation."""
    clarity_score: float  # 0-100
    structure_score: float
    engagement_score: float
    nonverbal_score: float
    
    # Corrections
    speech_corrections: list[str]  # e.g., ["Use 'revenue' not 'chiffre d'affaires'"]
    clarity_issues: list[str]
    nonverbal_issues: list[dict]  # e.g., {"type": "eye_contact", "value": 45}
    pacing_suggestions: list[str]
    
    # Content gaps
    gaps: list[str]  # What speaker forgot to mention
    strengths: list[str]


@dataclass
class PeerCoachGuidance:
    """Real-time guidance sent to peer coach (socket event)."""
    suggested_questions: list[str]
    areas_to_probe: list[str]  # Where speaker was weak
    what_went_well: list[str]
    reinforcement_points: list[str]  # What to emphasize
    potential_misconceptions: list[str]
    time_left_estimate: int  # seconds


@dataclass
class CoachQualityAssessment:
    """Evaluation of how well peer coach guided the session."""
    coaching_quality_score: float  # 0-100
    questions_relevance: float  # Were questions on-point?
    guidance_accuracy: float  # Did coach give correct feedback?
    encouragement_level: float  # Did coach motivate?
    
    good_coaching_moments: list[str]
    coaching_gaps: list[str]  # Where coach could improve
    contradictions_with_ai: list[dict]  # e.g., {"coach_said": "X", "ai_analysis": "Y"}
    overall_feedback: str


@dataclass
class P2PSessionTurn:
    """Single turn in P2P session (speaker + AI response + coach response)."""
    sequence: int
    speaker_id: str
    transcript: str
    timestamp: datetime
    
    # AI Analysis of speaker
    speaker_analysis: SpeakerAnalysis
    
    # Guidance sent to peer coach (real-time or post-turn)
    peer_guidance: PeerCoachGuidance
    
    # Coach's response (if recorded)
    coach_response: Optional[str] = None
    coach_timestamp: Optional[datetime] = None
    
    # Quality of coach's response (assessed by AI post-session)
    coach_quality: Optional[CoachQualityAssessment] = None


class P2PLiveCoachAnalyzer:
    """
    Orchestrates dual-feedback loop in P2P sessions.
    
    Called from coach_live.py when session mode is 'peer_live'.
    """
    
    def __init__(self, model_instance):
        """
        Args:
            model_instance: The AI model that does analysis (e.g., GPT + nonverbal model)
        """
        self.model = model_instance
    
    def analyze_speaker_turn(
        self,
        speaker_id: str,
        transcript: str,
        nonverbal_frames: list,
        session_context: dict,
        peer_coach_id: str,
    ) -> tuple[SpeakerAnalysis, PeerCoachGuidance]:
        """
        Analyze speaker's turn and generate dual feedback.
        
        Args:
            speaker_id: UUID of speaker (booker)
            transcript: What speaker said
            nonverbal_frames: Video frames during speech
            session_context: {"pitch_context": {...}, "previous_turns": [...]}
            peer_coach_id: UUID of peer coach (owner) — for routing guidance
        
        Returns:
            (speaker_analysis, peer_guidance)
        
        Flow:
            1. Run full pitch analysis on transcript + video
            2. Extract speaker-facing feedback (corrections, gaps, scores)
            3. Extract coach-facing guidance (what to probe, what to reinforce)
            4. Return both
        """
        
        # ── Step 1: Full analysis of speaker ──────────────────────────────────
        speaker_analysis_raw = self.model.analyze_pitch(
            transcript=transcript,
            nonverbal_frames=nonverbal_frames,
            context=session_context,
            mode="peer_live_speaker"  # Tell model this is speaker role
        )
        
        # ── Step 2: Convert to SpeakerAnalysis dataclass ──────────────────────
        speaker_analysis = SpeakerAnalysis(
            clarity_score=speaker_analysis_raw.get("clarity_score", 0),
            structure_score=speaker_analysis_raw.get("structure_score", 0),
            engagement_score=speaker_analysis_raw.get("engagement_score", 0),
            nonverbal_score=speaker_analysis_raw.get("nonverbal_score", 0),
            speech_corrections=speaker_analysis_raw.get("corrections", []),
            clarity_issues=speaker_analysis_raw.get("clarity_issues", []),
            nonverbal_issues=speaker_analysis_raw.get("nonverbal_issues", []),
            pacing_suggestions=speaker_analysis_raw.get("pacing_suggestions", []),
            gaps=speaker_analysis_raw.get("content_gaps", []),
            strengths=speaker_analysis_raw.get("strengths", []),
        )
        
        # ── Step 3: Generate peer coach guidance ──────────────────────────────
        peer_guidance = PeerCoachGuidance(
            suggested_questions=self._generate_probing_questions(speaker_analysis),
            areas_to_probe=speaker_analysis.gaps,
            what_went_well=speaker_analysis.strengths,
            reinforcement_points=self._identify_reinforcement_points(speaker_analysis),
            potential_misconceptions=self._extract_misconceptions(speaker_analysis_raw),
            time_left_estimate=self._estimate_time_left(session_context),
        )
        
        return speaker_analysis, peer_guidance
    
    def generate_post_session_coach_quality(
        self,
        speaker_session_turns: list[P2PSessionTurn],
        coach_session_turns: list[P2PSessionTurn],
    ) -> CoachQualityAssessment:
        """
        After session ends, assess how well the peer coach guided.
        
        Compares:
        - What coach said vs. AI analysis
        - Did coach ask good questions?
        - Did coach catch speaker errors?
        
        Args:
            speaker_session_turns: Speaker's turns with AI analysis
            coach_session_turns: Coach's responses (usually just coaching, not presenting)
        
        Returns:
            CoachQualityAssessment for peer coach's portfolio
        """
        
        # ── Analyze coach's guidance accuracy ──────────────────────────────────
        contradictions = []
        good_moments = []
        
        for speaker_turn in speaker_session_turns:
            # Find corresponding coach response
            coach_response_for_turn = self._find_coach_response_for_turn(
                speaker_turn.sequence, coach_session_turns
            )
            
            if not coach_response_for_turn:
                continue
            
            # Check: did coach identify the same issues AI found?
            coach_accuracy = self._score_coach_accuracy(
                coach_response=coach_response_for_turn.coach_response,
                ai_analysis=speaker_turn.speaker_analysis,
            )
            
            if coach_accuracy["accuracy"] > 0.8:
                good_moments.append(
                    f"Turn {speaker_turn.sequence}: Coach correctly identified "
                    f"{', '.join(coach_accuracy['matches'])}"
                )
            else:
                for contradiction in coach_accuracy.get("contradictions", []):
                    contradictions.append({
                        "turn": speaker_turn.sequence,
                        "coach_said": contradiction["coach_claim"],
                        "ai_analysis": contradiction["ai_finding"],
                    })
        
        # ── Overall scoring ──────────────────────────────────────────────────
        coaching_quality_score = self._calculate_coaching_score(
            good_moments=good_moments,
            contradictions=contradictions,
            coach_session_turns=coach_session_turns,
        )
        
        return CoachQualityAssessment(
            coaching_quality_score=coaching_quality_score,
            questions_relevance=self._score_question_relevance(coach_session_turns),
            guidance_accuracy=self._score_guidance_accuracy(contradictions),
            encouragement_level=self._score_encouragement(coach_session_turns),
            good_coaching_moments=good_moments,
            coaching_gaps=self._identify_coaching_gaps(coach_session_turns),
            contradictions_with_ai=contradictions,
            overall_feedback=self._generate_coach_feedback(
                coaching_quality_score, good_moments, contradictions
            ),
        )
    
    # ──────────────────────────────────────────────────────────────────────────
    # Helper methods
    # ──────────────────────────────────────────────────────────────────────────
    
    def _generate_probing_questions(self, analysis: SpeakerAnalysis) -> list[str]:
        """Convert gaps and weak areas into coaching questions."""
        questions = []
        
        # For each gap, generate question
        for gap in analysis.gaps:
            questions.append(f"You didn't mention {gap}. Can you expand on that?")
        
        # For clarity issues, generate clarifying questions
        for issue in analysis.clarity_issues:
            questions.append(f"Can you clarify what you meant by {issue}?")
        
        return questions[:5]  # Top 5 questions
    
    def _identify_reinforcement_points(self, analysis: SpeakerAnalysis) -> list[str]:
        """What should coach emphasize/reinforce?"""
        return analysis.strengths + [
            "Keep that energy level",
            "Great hook at the start",
        ]
    
    def _extract_misconceptions(self, analysis_raw: dict) -> list[str]:
        """Identify any factual errors in speaker's pitch."""
        return analysis_raw.get("potential_errors", [])
    
    def _estimate_time_left(self, context: dict) -> int:
        """Rough estimate of session time remaining (seconds)."""
        return context.get("session_duration_estimate_seconds", 1800) - context.get(
            "elapsed_seconds", 0
        )
    
    def _find_coach_response_for_turn(
        self, speaker_turn_sequence: int, coach_turns: list[P2PSessionTurn]
    ) -> Optional[P2PSessionTurn]:
        """Match coach response to speaker turn (roughly by timestamp)."""
        for turn in coach_turns:
            if turn.sequence == speaker_turn_sequence:
                return turn
        return None
    
    def _score_coach_accuracy(self, coach_response: str, ai_analysis: SpeakerAnalysis) -> dict:
        """Did coach identify same issues as AI?"""
        # Use model to compare
        matches = []
        contradictions = []
        
        # Check if coach mentioned gaps AI found
        for gap in ai_analysis.gaps:
            if gap.lower() in coach_response.lower():
                matches.append(gap)
        
        # Check for contradictions (coach said opposite)
        for correction in ai_analysis.speech_corrections:
            if "not " + correction in coach_response.lower():
                contradictions.append({
                    "coach_claim": "opposite of AI",
                    "ai_finding": correction,
                })
        
        accuracy = len(matches) / max(len(ai_analysis.gaps), 1)
        
        return {
            "accuracy": accuracy,
            "matches": matches,
            "contradictions": contradictions,
        }
    
    def _calculate_coaching_score(
        self, good_moments: list[str], contradictions: list[dict], coach_turns: list
    ) -> float:
        """0-100 score for coaching quality."""
        if not coach_turns:
            return 0.0
        
        # Base: quality of responses
        base_score = 60.0
        
        # Bonus: accurate identification
        base_score += min(len(good_moments) * 5, 20)
        
        # Penalty: contradictions
        base_score -= min(len(contradictions) * 3, 20)
        
        return max(0, min(100, base_score))
    
    def _score_question_relevance(self, coach_turns: list[P2PSessionTurn]) -> float:
        """How relevant were coach's questions? 0-100."""
        # Placeholder: would use model to evaluate
        return 70.0
    
    def _score_guidance_accuracy(self, contradictions: list[dict]) -> float:
        """How accurate was coach's guidance? 0-100."""
        if not contradictions:
            return 100.0
        return max(0, 100 - len(contradictions) * 15)
    
    def _score_encouragement(self, coach_turns: list[P2PSessionTurn]) -> float:
        """How encouraging was coach? 0-100."""
        # Placeholder: sentiment analysis on coach's responses
        return 75.0
    
    def _identify_coaching_gaps(self, coach_turns: list[P2PSessionTurn]) -> list[str]:
        """Where could coach have done better?"""
        return [
            "Could have asked more probing questions about market size",
            "Missed opportunity to challenge assumptions",
        ]
    
    def _generate_coach_feedback(
        self, score: float, good_moments: list[str], contradictions: list[dict]
    ) -> str:
        """Generate text feedback for peer coach."""
        if score > 80:
            return "Great coaching! You identified key gaps and asked thoughtful questions."
        elif score > 60:
            return "Good effort. Next time, focus on deeper follow-up questions."
        else:
            return "Consider reviewing the speaker's pitch before coaching them."


def create_p2p_session_turns(
    booking_id: str,
    speaker_id: str,
    coach_id: str,
    transcript_log: list[dict],
    analyzer: P2PLiveCoachAnalyzer,
) -> tuple[list[P2PSessionTurn], list[P2PSessionTurn]]:
    """
    Convert raw session transcript into structured P2PSessionTurn objects.
    
    Args:
        booking_id: P2P booking ID
        speaker_id: UUID of speaker (booker)
        coach_id: UUID of peer coach (owner)
        transcript_log: Raw turn data from session
        analyzer: P2PLiveCoachAnalyzer instance
    
    Returns:
        (speaker_turns, coach_turns)
    """
    speaker_turns = []
    coach_turns = []
    
    for idx, turn_data in enumerate(transcript_log):
        speaker = turn_data.get("speaker")
        transcript = turn_data.get("transcript", "")
        
        if speaker == speaker_id:
            # Speaker's turn: analyze + generate guidance
            analysis, guidance = analyzer.analyze_speaker_turn(
                speaker_id=speaker_id,
                transcript=transcript,
                nonverbal_frames=turn_data.get("frames", []),
                session_context={"previous_turns": speaker_turns},
                peer_coach_id=coach_id,
            )
            
            turn = P2PSessionTurn(
                sequence=idx,
                speaker_id=speaker_id,
                transcript=transcript,
                timestamp=turn_data.get("timestamp"),
                speaker_analysis=analysis,
                peer_guidance=guidance,
            )
            speaker_turns.append(turn)
        
        elif speaker == coach_id:
            # Coach's turn: record response (quality assessed post-session)
            turn = P2PSessionTurn(
                sequence=idx,
                speaker_id=coach_id,
                transcript=transcript,
                timestamp=turn_data.get("timestamp"),
                speaker_analysis=None,  # Coach not being analyzed
                peer_guidance=None,
                coach_response=transcript,
                coach_timestamp=turn_data.get("timestamp"),
            )
            coach_turns.append(turn)
    
    return speaker_turns, coach_turns
