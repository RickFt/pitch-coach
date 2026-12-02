import uuid

from src.evaluation.api import API_KEY, app
from src.evaluation.evaluation_engine import EvaluationVertical, ScoringEngine
from src.evaluation.recrutement import EvaluationQuestion, RecrutementEvaluator
from src.evaluation.verticals import MultiLanguageSupport


class _BrokenModel:
    def predict(self, payload):
        raise RuntimeError("model inference failed")


def _sample_raw_scores(vertical: EvaluationVertical):
    criteria = ScoringEngine.get_criteria(vertical)
    keys = list(criteria.keys())
    # Intentionally incomplete + noisy input to validate imputation and sanitization.
    payload = {keys[0]: 7.8}
    if len(keys) > 1:
        payload[keys[1]] = "invalid"
    return payload


def test_predict_scores_all_verticals_complete_and_bounded():
    for vertical in EvaluationVertical:
        criteria = ScoringEngine.get_criteria(vertical)
        predicted = ScoringEngine.predict_scores(
            vertical=vertical,
            raw_scores=_sample_raw_scores(vertical),
            transcript="Business context with measurable impact and clear outcomes.",
            duration_seconds=160,
            context={"expected_duration_seconds": 180, "language": "en"},
        )

        assert set(predicted.keys()) == set(criteria.keys())
        assert all(0.0 <= v <= 10.0 for v in predicted.values())


def test_predict_scores_survives_model_failure_with_fallback():
    vertical = EvaluationVertical.PITCH
    ScoringEngine._MODEL_CACHE[vertical] = _BrokenModel()

    try:
        predicted = ScoringEngine.predict_scores(
            vertical=vertical,
            raw_scores={"hook": 8.0, "problem_clarity": 7.0},
            transcript="We solve a painful workflow problem with measurable ROI.",
            duration_seconds=120,
            context={"audience_type": "investors"},
        )
        assert predicted
        assert all(0.0 <= v <= 10.0 for v in predicted.values())
    finally:
        ScoringEngine._MODEL_CACHE.pop(vertical, None)


def test_non_native_profile_softens_clarity_penalty():
    raw = {"clarity": 5.0, "structure": 5.0, "delivery": 5.0, "relevance": 5.0, "confidence": 5.0}
    transcript = "I explain project impact and stakeholder decisions under pressure."

    base = ScoringEngine.predict_scores(
        vertical=EvaluationVertical.RECRUTEMENT,
        raw_scores=raw,
        transcript=transcript,
        duration_seconds=140,
        context={"language": "en"},
    )
    with_profile = ScoringEngine.predict_scores(
        vertical=EvaluationVertical.RECRUTEMENT,
        raw_scores=raw,
        transcript=transcript,
        duration_seconds=140,
        context={
            "language": "en",
            "user_profile": {"native_language": "fr", "target_language": "en"},
        },
    )

    assert with_profile["clarity"] >= base["clarity"]


def test_accessibility_profile_adjusts_delivery_confidence():
    raw = {"clarity": 6.0, "structure": 6.0, "delivery": 5.0, "relevance": 6.0, "confidence": 5.0}
    transcript = "I delivered product changes with ownership and measurable outcomes."

    base = ScoringEngine.predict_scores(
        vertical=EvaluationVertical.RECRUTEMENT,
        raw_scores=raw,
        transcript=transcript,
        duration_seconds=130,
        context={"language": "en"},
    )
    adjusted = ScoringEngine.predict_scores(
        vertical=EvaluationVertical.RECRUTEMENT,
        raw_scores=raw,
        transcript=transcript,
        duration_seconds=130,
        context={
            "language": "en",
            "user_profile": {"accessibility_needs": ["speech_impediment"]},
        },
    )

    assert adjusted["delivery"] >= base["delivery"]
    assert adjusted["confidence"] >= base["confidence"]


def test_input_quality_penalizes_noisy_transcript():
    clean = ScoringEngine._estimate_input_quality(
        transcript="Clear structured business explanation with metrics and decisions.",
        duration_seconds=180,
        context={"expected_duration_seconds": 180},
    )
    noisy = ScoringEngine._estimate_input_quality(
        transcript="... ... � [inaudible] a a a ???",
        duration_seconds=30,
        context={"expected_duration_seconds": 180},
    )

    assert clean > noisy


def test_uncertainty_penalty_reduces_incoherent_weighted_score():
    weights = {"a": 0.5, "b": 0.5}
    coherent = {"a": 7.0, "b": 7.0}
    incoherent = {"a": 10.0, "b": 4.0}

    score_coherent = ScoringEngine.calculate_weighted_score(coherent, weights)
    score_incoherent = ScoringEngine.calculate_weighted_score(incoherent, weights)

    assert score_coherent > score_incoherent


def test_robust_postprocess_shrinks_extreme_outlier():
    scores = {"x": 1.0, "y": 2.0, "z": 10.0}
    processed = ScoringEngine._robust_postprocess(scores, quality=0.3, disagreement=2.0, prior=5.0)
    assert processed["z"] < 10.0
    assert 0.0 <= processed["z"] <= 10.0


def test_evaluation_feedback_contains_confidence_band():
    from src.evaluation.evaluation_engine import EvaluationService

    service = EvaluationService(use_llm=False)
    result = service.evaluate(
        candidate_id="cand_conf_1",
        session_id="sess_conf_1",
        vertical=EvaluationVertical.RECRUTEMENT,
        transcript="Structured explanation with stakeholder alignment and measurable impact.",
        duration_seconds=180,
        raw_scores={"clarity": 7.5, "structure": 7.2, "delivery": 7.1, "relevance": 7.7, "confidence": 7.0},
        integrity_flags=[],
        integrity_score=98.0,
    )

    assert "Confidence band" in result.detailed_feedback
    assert "Score uncertainty" in result.detailed_feedback


def test_recrutement_evaluation_accepts_user_profile_context():
    evaluator = RecrutementEvaluator(use_llm=False)
    question = EvaluationQuestion(
        question_id=f"q_{uuid.uuid4().hex[:8]}",
        text="Describe a complex stakeholder decision you handled.",
        vertical="recrutement",
        difficulty="medium",
        expected_duration_seconds=180,
        language="en",
    )
    evaluator.question_store.add_question(question)
    cand = evaluator.candidate_store.create_candidate("qa@example.com", "QA Candidate")
    sub = evaluator.candidate_store.record_submission(
        candidate_id=cand.candidate_id,
        question_id=question.question_id,
        video_url="https://example.com/video.mp4",
        transcript="I aligned product, legal and ops with a risk-based rollout.",
        duration_seconds=170,
        proctoring_data={"tab_switches": 1},
    )

    result = evaluator.evaluate_submission(
        submission_id=sub.submission_id,
        raw_scores={"clarity": 7.0, "structure": 7.0, "delivery": 6.5, "relevance": 7.5, "confidence": 6.5},
        user_profile={"native_language": "fr", "target_language": "en", "experience_level": "junior"},
    )

    assert result.vertical == "recrutement"
    assert result.scores
    assert "Model pipeline: calibrated_ml_v2" in result.detailed_feedback


def test_pitch_api_accepts_user_profile_payload():
    payload = {
        "candidate_id": "cand_api_profile",
        "title": "B2B Risk Platform",
        "transcript": "We reduce compliance incidents with measurable controls and faster audits.",
        "duration_seconds": 180,
        "raw_scores": {
            "hook": 7.0,
            "problem_clarity": 7.5,
            "value_proposition": 7.2,
            "persuasion": 6.8,
            "call_to_action": 7.1,
        },
        "audience_type": "investors",
        "language": "en",
        "user_profile": {
            "native_language": "es",
            "target_language": "en",
            "experience_level": "mid",
            "role": "founder",
        },
    }

    with app.test_client() as client:
        resp = client.post(
            "/api/v1/pitch/evaluate",
            json=payload,
            headers={"X-API-Key": API_KEY},
        )

    assert resp.status_code == 201
    data = resp.get_json()
    assert data["success"] is True
    assert "scores" in data


def test_sales_multilang_coverage_matches_required_languages():
    expected = {"en", "fr", "es", "de", "it", "ja", "zh"}
    assert expected.issubset(set(MultiLanguageSupport.SUPPORTED_LANGUAGES))


def test_presentation_executives_audience_is_explicitly_supported():
    scores = ScoringEngine.predict_scores(
        vertical=EvaluationVertical.PRESENTATION,
        raw_scores={
            "structure": 7.0,
            "clarity": 7.0,
            "pacing": 7.0,
            "presence": 7.0,
            "storytelling": 7.0,
            "confidence": 7.0,
        },
        transcript="This strategy aligns budget priorities, portfolio risks and executive decisions.",
        duration_seconds=240,
        context={"audience_type": "executives", "language": "en", "expected_duration_seconds": 300},
    )
    assert set(scores.keys()) == {"structure", "clarity", "pacing", "presence", "storytelling", "confidence"}
    assert all(0.0 <= v <= 10.0 for v in scores.values())
