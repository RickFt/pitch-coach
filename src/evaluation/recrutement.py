"""
Recrutement Vertical for AI Evaluation Platform

Handles:
- Custom question management per client
- Candidate submission + recording
- Proctoring detection
- Auto-shortlisting based on scores
- Multi-language support
"""

import json
import uuid
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from enum import Enum
import statistics

from src.evaluation.evaluation_engine import (
    EvaluationService,
    EvaluationVertical,
    EvaluationResult,
    ScoringEngine,
)


class CandidateStatus(Enum):
    """Candidate application status"""
    INVITED = "invited"
    IN_PROGRESS = "in_progress"
    SUBMITTED = "submitted"
    EVALUATED = "evaluated"
    SHORTLISTED = "shortlisted"
    REJECTED = "rejected"
    INTERVIEWED = "interviewed"


@dataclass
class EvaluationQuestion:
    """Single evaluation question"""
    question_id: str
    text: str
    vertical: str  # recrutement, sales_training, etc
    difficulty: str  # easy, medium, hard
    expected_duration_seconds: int
    language: str = "en"
    evaluation_criteria: Dict[str, float] = None  # Criteria weights for this Q


@dataclass
class CandidateSubmission:
    """Candidate's response to questions"""
    submission_id: str
    candidate_id: str
    question_id: str
    video_url: str  # URL to stored video file
    transcript: str
    duration_seconds: int
    recorded_at: str
    proctoring_data: Dict  # Tab switches, camera status, etc


@dataclass
class CandidateProfile:
    """Candidate evaluation summary"""
    candidate_id: str
    email: str
    name: str
    status: str  # CandidateStatus enum
    submissions: List[CandidateSubmission]
    evaluations: List[EvaluationResult]  # One per submission
    overall_score: float
    shortlist_recommended: bool
    notes: str = ""
    created_at: str = ""
    updated_at: str = ""


class RecrutementQuestionStore:
    """Manages questions per client (in-memory for MVP, DB for production)"""
    
    def __init__(self):
        self.questions: Dict[str, EvaluationQuestion] = {}
        self.question_sets: Dict[str, List[str]] = {}  # Sets of question IDs per client
    
    def add_question(self, question: EvaluationQuestion):
        """Add a new question"""
        self.questions[question.question_id] = question
    
    def create_question_set(
        self,
        client_id: str,
        name: str,
        questions: List[EvaluationQuestion]
    ) -> str:
        """Create a set of questions for a client (for an open position)"""
        set_id = str(uuid.uuid4())
        question_ids = [q.question_id for q in questions]
        self.question_sets[set_id] = question_ids
        
        # Store questions
        for q in questions:
            self.add_question(q)
        
        return set_id
    
    def get_question_set(self, set_id: str) -> List[EvaluationQuestion]:
        """Get all questions in a set"""
        question_ids = self.question_sets.get(set_id, [])
        return [self.questions[qid] for qid in question_ids if qid in self.questions]
    
    def get_question(self, question_id: str) -> Optional[EvaluationQuestion]:
        """Get single question"""
        return self.questions.get(question_id)


class CandidateStore:
    """Manages candidate profiles and submissions (in-memory for MVP, DB for production)"""
    
    def __init__(self):
        self.candidates: Dict[str, CandidateProfile] = {}
        self.submissions: Dict[str, CandidateSubmission] = {}
    
    def create_candidate(
        self,
        email: str,
        name: str,
        notes: str = ""
    ) -> CandidateProfile:
        """Register a new candidate"""
        candidate_id = f"cand_{uuid.uuid4().hex[:8]}"
        profile = CandidateProfile(
            candidate_id=candidate_id,
            email=email,
            name=name,
            status=CandidateStatus.INVITED.value,
            submissions=[],
            evaluations=[],
            overall_score=0.0,
            shortlist_recommended=False,
            notes=notes,
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        self.candidates[candidate_id] = profile
        return profile
    
    def record_submission(
        self,
        candidate_id: str,
        question_id: str,
        video_url: str,
        transcript: str,
        duration_seconds: int,
        proctoring_data: Dict,
    ) -> CandidateSubmission:
        """Record candidate's submission"""
        submission_id = f"sub_{uuid.uuid4().hex[:8]}"
        submission = CandidateSubmission(
            submission_id=submission_id,
            candidate_id=candidate_id,
            question_id=question_id,
            video_url=video_url,
            transcript=transcript,
            duration_seconds=duration_seconds,
            recorded_at=datetime.now(timezone.utc).isoformat(),
            proctoring_data=proctoring_data,
        )
        self.submissions[submission_id] = submission
        
        # Add to candidate profile
        if candidate_id in self.candidates:
            self.candidates[candidate_id].submissions.append(submission)
            self.candidates[candidate_id].status = CandidateStatus.IN_PROGRESS.value
        
        return submission
    
    def get_candidate(self, candidate_id: str) -> Optional[CandidateProfile]:
        """Get candidate profile"""
        return self.candidates.get(candidate_id)
    
    def get_submission(self, submission_id: str) -> Optional[CandidateSubmission]:
        """Get submission"""
        return self.submissions.get(submission_id)


class RecrutementEvaluator:
    """Handles evaluation + shortlisting for recrutement vertical"""
    
    def __init__(self, use_llm: bool = False):
        self.eval_service = EvaluationService(use_llm=use_llm)
        self.question_store = RecrutementQuestionStore()
        self.candidate_store = CandidateStore()
        
        # Shortlisting thresholds (configurable per client)
        self.shortlist_threshold = 7.0  # Score >= 7.0 = shortlist
        self.reject_threshold = 5.0  # Score < 5.0 = reject
    
    def evaluate_submission(
        self,
        submission_id: str,
        raw_scores: Dict[str, float],
        integrity_flags: List[str] = None,
        user_profile: Optional[Dict[str, object]] = None,
    ) -> EvaluationResult:
        """
        Evaluate a candidate submission
        
        Args:
            submission_id: ID of submission to evaluate
            raw_scores: Scores for each criterion (0-10)
            integrity_flags: Any proctoring violations detected
            
        Returns:
            EvaluationResult
        """
        submission = self.candidate_store.get_submission(submission_id)
        if not submission:
            raise ValueError(f"Submission {submission_id} not found")

        question = self.question_store.get_question(submission.question_id)
        ml_scores = ScoringEngine.predict_scores(
            vertical=EvaluationVertical.RECRUTEMENT,
            raw_scores=raw_scores,
            transcript=submission.transcript,
            duration_seconds=submission.duration_seconds,
            context={
                "question_id": submission.question_id,
                "question_difficulty": question.difficulty if question else "medium",
                "expected_duration_seconds": question.expected_duration_seconds if question else 180,
                "language": question.language if question else "en",
                "proctoring": submission.proctoring_data or {},
                "user_profile": user_profile or {},
            },
        )
        
        # Evaluate using core engine
        result = self.eval_service.evaluate(
            candidate_id=submission.candidate_id,
            session_id=submission_id,
            vertical=EvaluationVertical.RECRUTEMENT,
            transcript=submission.transcript,
            duration_seconds=submission.duration_seconds,
            raw_scores=ml_scores,
            integrity_flags=integrity_flags or [],
            integrity_score=self._calculate_integrity_score(submission.proctoring_data, integrity_flags),
        )

        # Add explicit model trace to simplify audit/debug during hiring decisions.
        result.detailed_feedback += "\n\nModel pipeline: calibrated_ml_v2"
        
        # Update candidate profile
        candidate = self.candidate_store.get_candidate(submission.candidate_id)
        if candidate:
            candidate.evaluations.append(result)
            candidate.status = CandidateStatus.EVALUATED.value
            candidate.updated_at = datetime.now(timezone.utc).isoformat()
        
        return result
    
    def _calculate_integrity_score(
        self,
        proctoring_data: Dict,
        detected_flags: List[str]
    ) -> float:
        """Calculate session integrity score (0-100)"""
        score = 100.0
        
        # Deduct for each violation
        violation_penalties = {
            "tab_switch": 15,
            "camera_off": 20,
            "no_audio": 15,
            "copy_paste": 25,
            "keyboard_away": 10,
            "face_not_visible": 20,
        }
        
        for flag in (detected_flags or []):
            score -= violation_penalties.get(flag, 5)
        
        return max(0, score)
    
    def shortlist_candidates(
        self,
        candidates: List[str],
    ) -> Dict[str, Dict]:
        """
        Shortlist candidates based on scores
        
        Returns:
            {
                "shortlisted": [candidate dicts],
                "pending": [candidate dicts],
                "rejected": [candidate dicts],
            }
        """
        shortlisted = []
        pending = []
        rejected = []
        
        for cand_id in candidates:
            candidate = self.candidate_store.get_candidate(cand_id)
            if not candidate:
                continue
            
            # Calculate overall score
            if candidate.evaluations:
                overall = sum(e.total_score for e in candidate.evaluations) / len(candidate.evaluations)
            else:
                overall = 0.0
            
            # Integrity-aware adjusted score reduces false positives in shortlisting.
            integrity_scores = [e.integrity_score for e in candidate.evaluations] if candidate.evaluations else [100.0]
            avg_integrity = sum(integrity_scores) / len(integrity_scores)
            integrity_factor = avg_integrity / 100.0
            adjusted_overall = overall * (0.85 + 0.15 * integrity_factor)

            candidate.overall_score = round(adjusted_overall, 2)
            
            # Classify
            if adjusted_overall >= self.shortlist_threshold and avg_integrity >= 70.0:
                candidate.shortlist_recommended = True
                candidate.status = CandidateStatus.SHORTLISTED.value
                shortlisted.append(asdict(candidate))
            elif adjusted_overall < self.reject_threshold:
                candidate.status = CandidateStatus.REJECTED.value
                rejected.append(asdict(candidate))
            else:
                pending.append(asdict(candidate))
            
            candidate.updated_at = datetime.now(timezone.utc).isoformat()
        
        return {
            "shortlisted": sorted(shortlisted, key=lambda x: x["overall_score"], reverse=True),
            "pending": sorted(pending, key=lambda x: x["overall_score"], reverse=True),
            "rejected": sorted(rejected, key=lambda x: x["overall_score"], reverse=True),
        }
    
    def get_candidate_summary(self, candidate_id: str) -> Dict:
        """Get full candidate evaluation summary"""
        candidate = self.candidate_store.get_candidate(candidate_id)
        if not candidate:
            return {}

        integrity_scores = [e.integrity_score for e in candidate.evaluations] if candidate.evaluations else [100.0]
        avg_integrity = sum(integrity_scores) / len(integrity_scores)

        if candidate.evaluations:
            score_values = [e.total_score for e in candidate.evaluations]
            score_stddev = statistics.pstdev(score_values) if len(score_values) > 1 else 0.0
        else:
            score_stddev = 0.0

        if candidate.overall_score >= 8.0 and avg_integrity >= 85.0 and score_stddev <= 1.2:
            confidence = "High"
        elif candidate.overall_score >= 6.0 and avg_integrity >= 70.0:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        return {
            "candidate": asdict(candidate),
            "shortlist_recommended": candidate.shortlist_recommended,
            "next_step": "Interview" if candidate.shortlist_recommended else "Rejection",
            "confidence": confidence,
            "avg_integrity_score": round(avg_integrity, 2),
            "score_stability": round(score_stddev, 3),
        }


# Example usage
if __name__ == "__main__":
    # Initialize
    evaluator = RecrutementEvaluator(use_llm=False)
    
    # Create questions for a job posting
    questions = [
        EvaluationQuestion(
            question_id=f"q_{uuid.uuid4().hex[:8]}",
            text="Tell us about a challenging project you've led. What was the challenge and how did you handle it?",
            vertical="recrutement",
            difficulty="medium",
            expected_duration_seconds=180,
            language="en",
        ),
        EvaluationQuestion(
            question_id=f"q_{uuid.uuid4().hex[:8]}",
            text="How do you approach learning new technologies?",
            vertical="recrutement",
            difficulty="easy",
            expected_duration_seconds=120,
            language="en",
        ),
    ]
    
    # Create question set
    set_id = evaluator.question_store.create_question_set("client_001", "Senior Dev Role", questions)
    
    # Create candidates
    cand1 = evaluator.candidate_store.create_candidate("alice@example.com", "Alice Developer")
    cand2 = evaluator.candidate_store.create_candidate("bob@example.com", "Bob Coder")
    
    # Record submissions (mock data)
    sub1 = evaluator.candidate_store.record_submission(
        candidate_id=cand1.candidate_id,
        question_id=questions[0].question_id,
        video_url="https://example.com/video_cand1_q1.mp4",
        transcript="I led a project with 3 engineers...",
        duration_seconds=185,
        proctoring_data={"tab_switches": 0, "camera_status": "on"},
    )
    
    # Evaluate
    result = evaluator.evaluate_submission(
        submission_id=sub1.submission_id,
        raw_scores={
            "clarity": 8.0,
            "structure": 8.5,
            "delivery": 8.0,
            "relevance": 9.0,
            "confidence": 8.5,
        },
    )
    
    print("Evaluation Result:")
    print(json.dumps(result.to_dict(), indent=2))
    
    # Shortlist
    shortlist_result = evaluator.shortlist_candidates([cand1.candidate_id, cand2.candidate_id])
    print("\nShortlist Result:")
    print(json.dumps(shortlist_result, indent=2))
