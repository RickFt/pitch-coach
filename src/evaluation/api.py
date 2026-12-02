"""
B2B Evaluation Platform API (MVP)

Endpoints for on-premise deployment:
- Question management (CRUD)
- Candidate management
- Submission + evaluation
- Shortlisting
- Reports/analytics

No SaaS complexity: stateless, single-client instance
"""

from flask import Flask, request, jsonify
from typing import Dict, List, Optional
import uuid
from datetime import datetime
from functools import wraps

from src.evaluation.recrutement import RecrutementEvaluator
from src.evaluation.verticals import (
    SalesTrainingEvaluator,
    PresentationCoachingEvaluator,
    PitchTrainingEvaluator,
    MultiLanguageSupport,
)

app = Flask(__name__)

# Global evaluator instances (one per vertical)
recrutement_eval = RecrutementEvaluator(use_llm=False)
sales_eval = SalesTrainingEvaluator(use_llm=False)
presentation_eval = PresentationCoachingEvaluator(use_llm=False)
pitch_eval = PitchTrainingEvaluator(use_llm=False)

# Keep old name for backward compatibility
evaluator = recrutement_eval

# API Key for basic auth (would be more sophisticated in production)
API_KEY = "dev_key_12345"  # Set via environment variable in production


def require_api_key(f):
    """Simple API key decorator"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        key = request.headers.get("X-API-Key")
        if key != API_KEY:
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated_function


# ============================================================================
# QUESTION MANAGEMENT
# ============================================================================

@app.route("/api/v1/questions", methods=["POST"])
@require_api_key
def create_question():
    """Create a new evaluation question"""
    data = request.json
    
    from src.evaluation.recrutement import EvaluationQuestion
    
    question = EvaluationQuestion(
        question_id=f"q_{uuid.uuid4().hex[:8]}",
        text=data.get("text"),
        vertical=data.get("vertical", "recrutement"),
        difficulty=data.get("difficulty", "medium"),
        expected_duration_seconds=data.get("expected_duration_seconds", 180),
        language=data.get("language", "en"),
    )
    
    evaluator.question_store.add_question(question)
    
    return jsonify({
        "success": True,
        "question_id": question.question_id,
        "created_at": datetime.utcnow().isoformat(),
    }), 201


@app.route("/api/v1/question-sets", methods=["POST"])
@require_api_key
def create_question_set():
    """Create a set of questions for a job posting"""
    data = request.json
    
    question_ids = data.get("question_ids", [])
    questions = [
        evaluator.question_store.get_question(qid)
        for qid in question_ids
        if evaluator.question_store.get_question(qid)
    ]
    
    if not questions:
        return jsonify({"error": "No valid questions provided"}), 400
    
    set_id = evaluator.question_store.create_question_set(
        client_id=data.get("client_id", "default"),
        name=data.get("name", "Unnamed Set"),
        questions=questions,
    )
    
    return jsonify({
        "success": True,
        "set_id": set_id,
        "question_count": len(questions),
        "created_at": datetime.utcnow().isoformat(),
    }), 201


@app.route("/api/v1/question-sets/<set_id>", methods=["GET"])
@require_api_key
def get_question_set(set_id: str):
    """Get questions in a set"""
    questions = evaluator.question_store.get_question_set(set_id)
    
    if not questions:
        return jsonify({"error": "Question set not found"}), 404
    
    return jsonify({
        "set_id": set_id,
        "questions": [
            {
                "question_id": q.question_id,
                "text": q.text,
                "difficulty": q.difficulty,
                "expected_duration_seconds": q.expected_duration_seconds,
                "language": q.language,
            }
            for q in questions
        ],
    }), 200


# ============================================================================
# CANDIDATE MANAGEMENT
# ============================================================================

@app.route("/api/v1/candidates", methods=["POST"])
@require_api_key
def create_candidate():
    """Register a new candidate"""
    data = request.json
    
    candidate = evaluator.candidate_store.create_candidate(
        email=data.get("email"),
        name=data.get("name"),
        notes=data.get("notes", ""),
    )
    
    return jsonify({
        "success": True,
        "candidate_id": candidate.candidate_id,
        "email": candidate.email,
        "status": candidate.status,
        "created_at": candidate.created_at,
    }), 201


@app.route("/api/v1/candidates/<candidate_id>", methods=["GET"])
@require_api_key
def get_candidate(candidate_id: str):
    """Get candidate profile"""
    candidate = evaluator.candidate_store.get_candidate(candidate_id)
    
    if not candidate:
        return jsonify({"error": "Candidate not found"}), 404
    
    return jsonify({
        "candidate_id": candidate.candidate_id,
        "email": candidate.email,
        "name": candidate.name,
        "status": candidate.status,
        "overall_score": candidate.overall_score,
        "shortlist_recommended": candidate.shortlist_recommended,
        "submission_count": len(candidate.submissions),
        "evaluation_count": len(candidate.evaluations),
        "created_at": candidate.created_at,
        "updated_at": candidate.updated_at,
    }), 200


# ============================================================================
# SUBMISSIONS & EVALUATION
# ============================================================================

@app.route("/api/v1/submissions", methods=["POST"])
@require_api_key
def record_submission():
    """Record candidate's submission (video + transcript)"""
    data = request.json
    
    submission = evaluator.candidate_store.record_submission(
        candidate_id=data.get("candidate_id"),
        question_id=data.get("question_id"),
        video_url=data.get("video_url"),
        transcript=data.get("transcript"),
        duration_seconds=data.get("duration_seconds", 0),
        proctoring_data=data.get("proctoring_data", {}),
    )
    
    return jsonify({
        "success": True,
        "submission_id": submission.submission_id,
        "candidate_id": submission.candidate_id,
        "recorded_at": submission.recorded_at,
    }), 201


@app.route("/api/v1/submissions/<submission_id>/evaluate", methods=["POST"])
@require_api_key
def evaluate_submission(submission_id: str):
    """Evaluate a submission and generate feedback"""
    data = request.json
    
    try:
        result = evaluator.evaluate_submission(
            submission_id=submission_id,
            raw_scores=data.get("raw_scores", {}),
            integrity_flags=data.get("integrity_flags", []),
            user_profile=data.get("user_profile"),
        )
        
        return jsonify({
            "success": True,
            "evaluation_id": result.session_id,
            "candidate_id": result.candidate_id,
            "total_score": result.total_score,
            "scores": result.scores,
            "strengths": result.strengths,
            "weaknesses": result.weaknesses,
            "recommendations": result.recommendations,
            "integrity_score": result.integrity_score,
            "integrity_flags": result.integrity_flags,
            "evaluated_at": result.timestamp,
        }), 201
    except ValueError as e:
        return jsonify({"error": str(e)}), 404


# ============================================================================
# SHORTLISTING & REPORTS
# ============================================================================

@app.route("/api/v1/shortlist", methods=["POST"])
@require_api_key
def shortlist():
    """Shortlist candidates based on evaluation scores"""
    data = request.json
    candidate_ids = data.get("candidate_ids", [])
    
    if not candidate_ids:
        return jsonify({"error": "No candidate IDs provided"}), 400
    
    result = evaluator.shortlist_candidates(candidate_ids)
    
    return jsonify({
        "success": True,
        "shortlisted_count": len(result["shortlisted"]),
        "pending_count": len(result["pending"]),
        "rejected_count": len(result["rejected"]),
        "shortlisted": [
            {
                "candidate_id": c["candidate_id"],
                "name": c["name"],
                "email": c["email"],
                "overall_score": c["overall_score"],
            }
            for c in result["shortlisted"][:10]  # Top 10
        ],
        "pending": [
            {
                "candidate_id": c["candidate_id"],
                "name": c["name"],
                "email": c["email"],
                "overall_score": c["overall_score"],
            }
            for c in result["pending"][:5]
        ],
        "rejected_count_detail": len(result["rejected"]),
    }), 200


@app.route("/api/v1/candidates/<candidate_id>/summary", methods=["GET"])
@require_api_key
def get_candidate_summary(candidate_id: str):
    """Get full evaluation summary for a candidate"""
    summary = evaluator.get_candidate_summary(candidate_id)
    
    if not summary:
        return jsonify({"error": "Candidate not found"}), 404
    
    candidate = summary.get("candidate", {})
    return jsonify({
        "candidate_id": candidate.get("candidate_id"),
        "name": candidate.get("name"),
        "email": candidate.get("email"),
        "status": candidate.get("status"),
        "overall_score": candidate.get("overall_score"),
        "shortlist_recommended": summary.get("shortlist_recommended"),
        "next_step": summary.get("next_step"),
        "confidence": summary.get("confidence"),
        "submission_count": len(candidate.get("submissions", [])),
        "evaluation_count": len(candidate.get("evaluations", [])),
    }), 200


# ============================================================================
# HEALTH & STATUS
# ============================================================================

@app.route("/api/v1/health", methods=["GET"])
def health():
    """Health check"""
    return jsonify({
        "status": "ok",
        "version": "1.0.0-mvp",
        "service": "b2b-evaluation-platform",
        "timestamp": datetime.utcnow().isoformat(),
    }), 200


@app.route("/api/v1/status", methods=["GET"])
@require_api_key
def status():
    """Platform status summary"""
    return jsonify({
        "status": "operational",
        "candidates_total": len(recrutement_eval.candidate_store.candidates),
        "submissions_total": len(recrutement_eval.candidate_store.submissions),
        "questions_total": len(recrutement_eval.question_store.questions),
        "question_sets_total": len(recrutement_eval.question_store.question_sets),
        "supported_languages": MultiLanguageSupport.SUPPORTED_LANGUAGES,
        "supported_verticals": ["recrutement", "sales_training", "presentation", "pitch"],
        "timestamp": datetime.utcnow().isoformat(),
    }), 200


# ============================================================================
# SALES TRAINING ENDPOINTS
# ============================================================================

@app.route("/api/v1/sales/scenarios", methods=["POST"])
@require_api_key
def create_sales_scenario():
    """Create a sales training scenario"""
    data = request.json
    
    scenario = sales_eval.create_scenario(
        title=data.get("title"),
        description=data.get("description"),
        client_context=data.get("client_context"),
        sub_type=data.get("sub_type", "product_pitch"),
        language=data.get("language", "en"),
    )
    
    return jsonify({
        "success": True,
        "scenario_id": scenario.scenario_id,
        "title": scenario.title,
        "created_at": datetime.utcnow().isoformat(),
    }), 201


@app.route("/api/v1/sales/evaluate", methods=["POST"])
@require_api_key
def evaluate_sales_pitch():
    """Evaluate a sales pitch/call"""
    data = request.json
    
    try:
        result = sales_eval.evaluate_sales_pitch(
            candidate_id=data.get("candidate_id"),
            session_id=data.get("session_id", f"sess_{uuid.uuid4().hex[:8]}"),
            scenario_id=data.get("scenario_id"),
            transcript=data.get("transcript"),
            duration_seconds=data.get("duration_seconds", 0),
            raw_scores=data.get("raw_scores", {}),
            additional_metrics=data.get("additional_metrics"),
            user_profile=data.get("user_profile"),
        )
        
        # Translate if requested
        language = data.get("language", "en")
        if language != "en":
            result_dict = MultiLanguageSupport.translate_result(result, language)
        else:
            result_dict = {
                "evaluation_id": result.session_id,
                "candidate_id": result.candidate_id,
                "vertical": "sales_training",
                "total_score": result.total_score,
                "scores": result.scores,
                "strengths": result.strengths,
                "weaknesses": result.weaknesses,
                "recommendations": result.recommendations,
                "feedback": result.detailed_feedback,
                "evaluated_at": result.timestamp,
            }
        
        return jsonify({
            "success": True,
            **result_dict,
        }), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ============================================================================
# PRESENTATION COACHING ENDPOINTS
# ============================================================================

@app.route("/api/v1/presentations/evaluate", methods=["POST"])
@require_api_key
def evaluate_presentation():
    """Evaluate a presentation"""
    data = request.json
    
    try:
        result = presentation_eval.evaluate_presentation(
            candidate_id=data.get("candidate_id"),
            session_id=data.get("session_id", f"sess_{uuid.uuid4().hex[:8]}"),
            title=data.get("title"),
            transcript=data.get("transcript"),
            duration_seconds=data.get("duration_seconds", 0),
            raw_scores=data.get("raw_scores", {}),
            audience_type=data.get("audience_type", "general"),
            language=data.get("language", "en"),
            user_profile=data.get("user_profile"),
        )
        
        # Translate if requested
        language = data.get("language", "en")
        if language != "en":
            result_dict = MultiLanguageSupport.translate_result(result, language)
        else:
            result_dict = {
                "evaluation_id": result.session_id,
                "candidate_id": result.candidate_id,
                "vertical": "presentation",
                "total_score": result.total_score,
                "scores": result.scores,
                "strengths": result.strengths,
                "weaknesses": result.weaknesses,
                "recommendations": result.recommendations,
                "feedback": result.detailed_feedback,
                "evaluated_at": result.timestamp,
            }
        
        return jsonify({
            "success": True,
            **result_dict,
        }), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ============================================================================
# PITCH COACHING ENDPOINTS
# ============================================================================

@app.route("/api/v1/pitch/evaluate", methods=["POST"])
@require_api_key
def evaluate_pitch():
    """Evaluate a pitch for clients, investors, or jury"""
    data = request.json

    try:
        result = pitch_eval.evaluate_pitch(
            candidate_id=data.get("candidate_id"),
            session_id=data.get("session_id", f"sess_{uuid.uuid4().hex[:8]}"),
            title=data.get("title", "Untitled Pitch"),
            transcript=data.get("transcript", ""),
            duration_seconds=data.get("duration_seconds", 0),
            raw_scores=data.get("raw_scores", {}),
            audience_type=data.get("audience_type", "clients"),
            language=data.get("language", "en"),
            user_profile=data.get("user_profile"),
        )

        language = data.get("language", "en")
        if language != "en":
            result_dict = MultiLanguageSupport.translate_result(result, language)
        else:
            result_dict = {
                "evaluation_id": result.session_id,
                "candidate_id": result.candidate_id,
                "vertical": "pitch",
                "total_score": result.total_score,
                "scores": result.scores,
                "strengths": result.strengths,
                "weaknesses": result.weaknesses,
                "recommendations": result.recommendations,
                "feedback": result.detailed_feedback,
                "evaluated_at": result.timestamp,
            }

        return jsonify({
            "success": True,
            **result_dict,
        }), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ============================================================================
# MULTI-LANGUAGE SUPPORT
# ============================================================================

@app.route("/api/v1/languages", methods=["GET"])
@require_api_key
def get_supported_languages():
    """Get list of supported languages"""
    return jsonify({
        "supported_languages": MultiLanguageSupport.SUPPORTED_LANGUAGES,
        "available_verticals": {
            "recrutement": "Recruitment evaluation",
            "sales_training": "Sales pitch/call coaching",
            "presentation": "Presentation coaching",
            "pitch": "Pitch coaching for clients/investors/jury",
        },
    }), 200


@app.route("/api/v1/translate/<evaluation_id>", methods=["POST"])
@require_api_key
def translate_evaluation(evaluation_id: str):
    """Translate an evaluation result to a different language"""
    data = request.json
    target_language = data.get("language", "en")
    
    # This is a stub - in production, would retrieve evaluation from DB
    return jsonify({
        "success": True,
        "evaluation_id": evaluation_id,
        "target_language": target_language,
        "status": "Translation would happen here",
    }), 200


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
