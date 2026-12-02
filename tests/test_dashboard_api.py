from __future__ import annotations

import json
from pathlib import Path

import src.dashboard.app as dashboard

def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_api_samples_prefers_sample_with_real_coach_media(tmp_path, monkeypatch):
    root = tmp_path
    data = root / "data"

    sample_id = "sample_x"
    older_path = data / "raw_old" / "investor_pitch" / "speaker_a" / sample_id / f"{sample_id}.sample.json"
    newer_path = data / "raw_new" / "investor_pitch" / "speaker_a" / sample_id / f"{sample_id}.sample.json"

    older = {
        "sample_id": sample_id,
        "speaker_id": "speaker_a",
        "vertical": "investor_pitch",
        "tts_engine": "edge_tts:fr-FR-VivienneMultilingualNeural",
        "video_engine": "wav2lip",
        "coach_audio_path": f"data/raw_old/investor_pitch/speaker_a/{sample_id}/coach_audio.wav",
        "coach_response_path": f"data/raw_old/investor_pitch/speaker_a/{sample_id}/coach_response.mp4",
    }
    newer = {
        "sample_id": sample_id,
        "speaker_id": "speaker_a",
        "vertical": "investor_pitch",
        "tts_engine": "edge_tts:fr-FR-VivienneMultilingualNeural",
        "video_engine": "wav2lip",
        "coach_audio_path": f"data/raw_new/investor_pitch/speaker_a/{sample_id}/coach_audio.wav",
        "coach_response_path": f"data/raw_new/investor_pitch/speaker_a/{sample_id}/coach_response.mp4",
    }

    _write_json(older_path, older)
    _write_json(newer_path, newer)

    (data / "raw_new" / "investor_pitch" / "speaker_a" / sample_id / "coach_audio.wav").write_bytes(b"RIFFdemo")
    (data / "raw_new" / "investor_pitch" / "speaker_a" / sample_id / "coach_response.mp4").write_bytes(b"mp4demo")

    monkeypatch.setattr(dashboard, "ROOT", root)
    monkeypatch.setattr(dashboard, "DATA", data)

    client = dashboard.app.test_client()
    response = client.get("/api/samples")
    assert response.status_code == 200

    payload = response.get_json()
    assert len(payload) == 1
    item = payload[0]
    assert item["sample_id"] == sample_id
    assert item["has_coach_audio"] is True
    assert item["has_coach_video"] is True
    assert item["has_spoken_coach_audio"] is True
    assert item["_run"] == "raw_new"
    assert item["video_engine"] == "wav2lip"


def test_api_health_exposes_expected_coverage_fields(tmp_path, monkeypatch):
    root = tmp_path
    data = root / "data"
    sample_id = "sample_health"
    sample_path = data / "raw_eval" / "investor_pitch" / "speaker_b" / sample_id / f"{sample_id}.sample.json"

    payload = {
        "sample_id": sample_id,
        "speaker_id": "speaker_b",
        "vertical": "investor_pitch",
        "tts_engine": "edge_tts:fr-FR-VivienneMultilingualNeural",
        "video_engine": "wav2lip",
        "agent_feedback": {"status": "ok"},
        "coach_audio_path": f"data/raw_eval/investor_pitch/speaker_b/{sample_id}/coach_audio.wav",
        "coach_response_path": f"data/raw_eval/investor_pitch/speaker_b/{sample_id}/coach_response.mp4",
    }
    _write_json(sample_path, payload)
    (data / "raw_eval" / "investor_pitch" / "speaker_b" / sample_id / "coach_audio.wav").write_bytes(b"RIFFdemo")
    (data / "raw_eval" / "investor_pitch" / "speaker_b" / sample_id / "coach_response.mp4").write_bytes(b"mp4demo")

    monkeypatch.setattr(dashboard, "ROOT", root)
    monkeypatch.setattr(dashboard, "DATA", data)

    client = dashboard.app.test_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    health = response.get_json()

    assert health["total_samples"] == 1
    assert health["coach_audio_coverage_pct"] == 100.0
    assert health["coach_video_coverage_pct"] == 100.0
    assert health["spoken_audio_coverage_pct"] == 100.0
    assert "reliability_index" in health
    assert "reliability_grade" in health


def test_api_presentation_returns_executive_and_quality_reports(tmp_path, monkeypatch):
    root = tmp_path
    data = root / "data"
    results = root / "results"
    sample_id = "sample_presentation"
    sample_path = data / "raw_demo" / "investor_pitch" / "speaker_c" / sample_id / f"{sample_id}.sample.json"

    payload = {
        "sample_id": sample_id,
        "speaker_id": "speaker_c",
        "vertical": "investor_pitch",
        "vertical_score": 72.0,
        "tts_engine": "edge_tts:fr-FR-VivienneMultilingualNeural",
        "video_engine": "wav2lip",
        "agent_feedback": {"status": "ok"},
        "coach_audio_path": f"data/raw_demo/investor_pitch/speaker_c/{sample_id}/coach_audio.wav",
        "coach_response_path": f"data/raw_demo/investor_pitch/speaker_c/{sample_id}/coach_response.mp4",
        "source": {"title": "Demo Pitch", "channel": "Demo Channel"},
    }
    _write_json(sample_path, payload)
    (data / "raw_demo" / "investor_pitch" / "speaker_c" / sample_id / "coach_audio.wav").write_bytes(b"RIFFdemo")
    (data / "raw_demo" / "investor_pitch" / "speaker_c" / sample_id / "coach_response.mp4").write_bytes(b"mp4demo")

    _write_json(
        results / "eval_run1_vs_run2.json",
        {
            "best": {
                "confidence": 0.469,
                "offset": 0,
                "min_dist": 11.776,
                "source_video": str(data / "raw_demo" / "investor_pitch" / "speaker_c" / sample_id / "coach_response.mp4"),
            }
        },
    )

    monkeypatch.setattr(dashboard, "ROOT", root)
    monkeypatch.setattr(dashboard, "DATA", data)

    client = dashboard.app.test_client()
    response = client.get("/api/presentation")
    assert response.status_code == 200

    presentation = response.get_json()
    assert "executive" in presentation
    assert "checks" in presentation
    assert "quality_reports" in presentation
    assert presentation["executive"]["latest_sample"]["sample_id"] == sample_id
    assert presentation["quality_reports"]


def test_api_coach_user_progress_aggregates_sessions(monkeypatch):
    dashboard.COACH_SESSIONS.clear()

    session_1 = {
        "session_id": "s1",
        "user_id": "u_demo",
        "sample_id": "sample_a",
        "vertical": "investor_pitch",
        "turns": [
            {
                "transcript": "probleme et solution",
                "analysis": {
                    "substance_score": 40,
                    "dimensions": {"problem": 42, "solution": 41},
                    "nonverbal": {"posture_score": 55, "eye_contact_score": 54, "gesture_score": 48},
                },
            },
            {
                "transcript": "traction en hausse",
                "analysis": {
                    "substance_score": 62,
                    "dimensions": {"problem": 61, "solution": 60},
                    "nonverbal": {"posture_score": 60, "eye_contact_score": 62, "gesture_score": 55},
                },
            },
        ],
    }
    session_2 = {
        "session_id": "s2",
        "user_id": "u_demo",
        "sample_id": "sample_b",
        "vertical": "investor_pitch",
        "turns": [
            {
                "transcript": "market et ask",
                "analysis": {
                    "substance_score": 52,
                    "dimensions": {"problem": 50, "solution": 53},
                    "nonverbal": {"posture_score": 58, "eye_contact_score": 57, "gesture_score": 52},
                },
            }
        ],
    }

    dashboard.COACH_SESSIONS["s1"] = session_1
    dashboard.COACH_SESSIONS["s2"] = session_2

    client = dashboard.app.test_client()
    response = client.get("/api/coach/users/u_demo/progress")
    assert response.status_code == 200
    payload = response.get_json()

    assert payload["user_id"] == "u_demo"
    assert payload["session_count"] == 2
    assert "dimension_series" in payload
    assert "problem" in payload["dimension_series"]
    assert len(payload["dimension_series"]["problem"]) >= 1


def test_api_coach_improvement_loop_returns_exam_verdict(monkeypatch):
    monkeypatch.setenv("PROJECTX_API_TOKEN", "test-token")
    dashboard.COACH_SESSIONS.clear()

    dashboard.COACH_SESSIONS["sess_loop"] = {
        "session_id": "sess_loop",
        "user_id": "u_loop",
        "vertical": "investor_pitch",
        "turns": [
            {
                "transcript": "euh notre produit aide les equipes mais on n'a pas encore beaucoup de chiffres",
                "analysis": {
                    "substance_score": 42,
                    "dimensions": {
                        "problem": 39,
                        "solution": 60,
                        "market": 52,
                        "traction": 31,
                        "business_model": 44,
                        "team": 58,
                        "ask": 36,
                        "unique_insight": 48,
                    },
                },
            }
        ],
    }

    client = dashboard.app.test_client()
    response = client.get(
        "/api/coach/sessions/sess_loop/improvement_loop",
        headers={"X-API-Token": "test-token"},
    )
    assert response.status_code == 200

    payload = response.get_json()
    plan = payload["plan"]
    assert "exam_verdict" in plan
    assert "rubric_spec" in plan
    assert "targeted_training" in plan
    assert plan["exam_verdict"]["label"] in {"not_ready", "practice_ready", "investor_ready"}
    assert "claim_consistency" in plan
    assert "claim_consistency" in plan["exam_verdict"]["gates"]


def test_api_coach_summary_returns_exam_verdict(monkeypatch):
    monkeypatch.setenv("PROJECTX_API_TOKEN", "test-token")
    dashboard.COACH_SESSIONS.clear()
    dashboard.COACH_SESSIONS["sess_summary"] = {
        "session_id": "sess_summary",
        "user_id": "u_summary",
        "vertical": "investor_pitch",
        "rubric": {
            "problem": 0.2,
            "solution": 0.2,
            "traction": 0.2,
            "market": 0.2,
            "ask": 0.2,
        },
        "turns": [
            {
                "turn_kind": "qa",
                "transcript": "nous avons 10 clients pilotes et cherchons 500k pour accelerer",
                "analysis": {
                    "substance_score": 63,
                    "dimensions": {
                        "problem": 60,
                        "solution": 62,
                        "market": 58,
                        "traction": 64,
                        "business_model": 55,
                        "team": 57,
                        "ask": 61,
                        "unique_insight": 52,
                    },
                    "nonverbal": {"posture_score": 62, "eye_contact_score": 63, "gesture_score": 56},
                },
            }
        ],
    }

    client = dashboard.app.test_client()
    response = client.get(
        "/api/coach/sessions/sess_summary/summary",
        headers={"X-API-Token": "test-token"},
    )
    assert response.status_code == 200
    payload = response.get_json()

    assert "exam_verdict" in payload
    assert payload["exam_verdict"]["label"] in {"not_ready", "practice_ready", "investor_ready"}
    assert "next_step" in payload


def test_api_coach_webrtc_signaling_roundtrip(monkeypatch):
    dashboard.COACH_SESSIONS.clear()
    dashboard.WEBRTC_SIGNALS.clear()

    dashboard.COACH_SESSIONS["sess_webrtc"] = {
        "session_id": "sess_webrtc",
        "user_id": "u_webrtc",
        "vertical": "investor_pitch",
        "turns": [],
    }

    client = dashboard.app.test_client()

    offer_resp = client.post("/api/coach/sessions/sess_webrtc/webrtc/offer", json={"sdp": "offer-sdp", "type": "offer"})
    assert offer_resp.status_code == 200

    answer_resp = client.post("/api/coach/sessions/sess_webrtc/webrtc/answer", json={"sdp": "answer-sdp", "type": "answer"})
    assert answer_resp.status_code == 200

    ice_resp = client.post("/api/coach/sessions/sess_webrtc/webrtc/ice", json={"candidate": "abc", "sdpMid": "0", "sdpMLineIndex": 0})
    assert ice_resp.status_code == 200

    state_resp = client.get("/api/coach/sessions/sess_webrtc/webrtc/state")
    assert state_resp.status_code == 200
    state = state_resp.get_json()

    assert state["has_offer"] is True
    assert state["has_answer"] is True
    assert state["ice_count"] == 1


def test_api_integrations_registry_returns_all_integrations():
    client = dashboard.app.test_client()
    response = client.get("/api/integrations/registry")
    assert response.status_code == 200
    payload = response.get_json()
    assert "integrations" in payload
    assert payload["total"] >= 10
    names = {i["name"] for i in payload["integrations"]}
    assert "asr_faster_whisper" in names
    assert "nonverbal_mediapipe" in names
    assert "video_wav2lip" in names
    assert "pipeline_ffmpeg" in names
    for item in payload["integrations"]:
        assert "status" in item
        assert item["status"] in ("healthy", "unavailable", "degraded", "unknown")
    assert "overall_status" in payload
    assert "critical_down" in payload


def test_api_integration_probe_single():
    client = dashboard.app.test_client()
    # Probe a known integration directly
    response = client.post("/api/integrations/pipeline_ffmpeg/probe")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["name"] == "pipeline_ffmpeg"
    assert "probe_result" in payload
    assert payload["probe_result"]["status"] in ("healthy", "unavailable", "degraded")

    # Unknown integration → 404
    response_bad = client.post("/api/integrations/does_not_exist/probe")
    assert response_bad.status_code == 404


def test_api_coach_session_diagnostics_explains_scores():
    dashboard.COACH_SESSIONS.clear()
    dashboard.COACH_SESSIONS["sess_diag"] = {
        "session_id": "sess_diag",
        "user_id": "u_diag",
        "vertical": "investor_pitch",
        "turns": [
            {
                "transcript": "euh notre solution est euh bonne euh pour le marche",
                "analysis": {
                    "substance_score": 28,
                    "dimensions": {"problem": 30, "solution": 32, "traction": 20},
                },
            },
            {
                "transcript": "Nous avons 15 clients pilotes avec 22 pourcent de retention mensuelle.",
                "analysis": {
                    "substance_score": 71,
                    "dimensions": {"problem": 65, "solution": 68, "traction": 72},
                },
            },
        ],
    }

    client = dashboard.app.test_client()
    response = client.get("/api/coach/sessions/sess_diag/diagnostics")
    assert response.status_code == 200
    payload = response.get_json()

    assert payload["session_id"] == "sess_diag"
    assert payload["turn_count"] == 2
    assert len(payload["turn_diagnostics"]) == 2
    # First turn should flag errors / warnings (low scores + high fillers)
    first_turn = payload["turn_diagnostics"][0]
    assert first_turn["error_count"] > 0 or first_turn["warning_count"] > 0
    assert "diagnostics" in first_turn
    # Session-level diagnostics
    assert "session_diagnostics" in payload
    assert "dimension_consistency" in payload
    assert payload["total_errors"] >= 0

    # 404 for unknown session
    r = client.get("/api/coach/sessions/doesnotexist/diagnostics")
    assert r.status_code == 404


def test_api_training_data_quality_empty_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "DATA", tmp_path / "data")

    client = dashboard.app.test_client()
    response = client.get("/api/training/data_quality")
    assert response.status_code == 200
    payload = response.get_json()

    assert "manifest_splits" in payload
    assert "yc_dimension_variance" in payload
    assert "quality_grade" in payload
    # With no data at all, train manifest is missing
    assert payload["manifest_splits"]["train"]["status"] == "missing"
    assert payload["total_samples"] == 0


def test_api_coach_user_progress_exposes_profile_summary(monkeypatch):
    dashboard.COACH_SESSIONS.clear()

    dashboard.COACH_SESSIONS["s_profile"] = {
        "session_id": "s_profile",
        "user_id": "u_profile",
        "sample_id": "sample_profile",
        "vertical": "investor_pitch",
        "turns": [
            {
                "transcript": "euh notre produit aide les equipes a mieux pitcher",
                "analysis": {
                    "substance_score": 41,
                    "dimensions": {"problem": 38, "solution": 44, "traction": 32},
                    "nonverbal": {"posture_score": 57, "eye_contact_score": 54, "gesture_score": 49},
                },
            },
            {
                "transcript": "nous avons 12 pilotes et une meilleure articulation du probleme",
                "analysis": {
                    "substance_score": 58,
                    "dimensions": {"problem": 55, "solution": 59, "traction": 40},
                    "nonverbal": {"posture_score": 61, "eye_contact_score": 58, "gesture_score": 52},
                },
            },
        ],
    }

    client = dashboard.app.test_client()
    response = client.get("/api/coach/users/u_profile/progress")
    assert response.status_code == 200
    payload = response.get_json()

    assert payload["user_id"] == "u_profile"
    assert payload["session_count"] == 1
    assert "profile_summary" in payload
    assert payload["profile_summary"]["recurrent_weak_dimensions"]
    assert payload["profile_summary"]["coaching_priorities"]


def test_api_coach_finalize_persists_trace_and_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECTX_API_TOKEN", "test-token")
    root = tmp_path
    data = root / "data"
    monkeypatch.setattr(dashboard, "ROOT", root)
    monkeypatch.setattr(dashboard, "DATA", data)
    dashboard.COACH_SESSIONS.clear()

    dashboard.COACH_SESSIONS["sess_finalize"] = {
        "session_id": "sess_finalize",
        "user_id": "u_finalize",
        "sample_id": "sample_finalize",
        "vertical": "investor_pitch",
        "live_stream": {"cumulative_transcript": "", "latest_transcript": ""},
        "pipeline_trace": [
            {"sequence": 0, "name": "session_created", "status": "ok", "ts": 1710000000},
            {"sequence": 1, "name": "turn_analyzed", "status": "ok", "ts": 1710000001},
        ],
        "turns": [
            {
                "turn_kind": "qa",
                "transcript": "notre traction progresse avec 15 pilotes actifs",
                "analysis": {
                    "substance_score": 64,
                    "dimensions": {"problem": 60, "solution": 66, "traction": 69},
                    "nonverbal": {"posture_score": 63, "eye_contact_score": 61, "gesture_score": 55},
                },
            }
        ],
    }

    client = dashboard.app.test_client()
    response = client.post(
        "/api/coach/sessions/sess_finalize/finalize",
        headers={"X-API-Token": "test-token"},
    )
    assert response.status_code == 200
    payload = response.get_json()

    assert payload["session_id"] == "sess_finalize"
    assert "trace_path" in payload
    assert "profile_path" in payload
    assert "exam_verdict" in (payload.get("summary") or {})
    assert "next_step" in (payload.get("summary") or {})
    assert (root / payload["trace_path"]).exists()
    assert (root / payload["profile_path"]).exists()


def test_api_coach_session_export_compact_schema(monkeypatch):
    import src.dashboard.app as dashboard
    from src.dashboard.app import app

    monkeypatch.setenv("PROJECTX_API_TOKEN", "test-token")
    dashboard.COACH_SESSIONS["test-export-77"] = {
        "session_id": "test-export-77",
        "user_id": "export-user",
        "vertical": "investor_pitch",
        "created_at": 1000000000,
        "turns": [
            {
                "transcript": "Hello investors. I want money.",
                "analysis": {
                    "substance_score": 45.0,
                    "dimensions": {"ask": 40.0, "traction": 30.0}
                }
            }
        ]
    }
    with app.test_client() as client:
        resp = client.get(
            "/api/coach/sessions/test-export-77/export",
            headers={"X-API-Token": "test-token"}
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["schema_version"] == "1.0"
        assert data["session_id"] == "test-export-77"
        assert data["vertical"] == "investor_pitch"
        assert data["timestamp_start"] == 1000000000
        
        # metrics
        assert data["metrics"]["turn_count"] == 1
        assert "overall_substance_score" in data["metrics"]
        assert "readiness_score" in data["metrics"]
        
        # verdict
        assert "exam_label" in data["verdict"]
        assert "not_ready" in str(data["verdict"]["exam_label"])
        assert "failed_gates" in data["verdict"]
        
        # turns
        assert len(data["turns"]) == 1
        assert data["turns"][0]["transcript"] == "Hello investors. I want money."
        assert data["turns"][0]["substance_score"] == 45.0


def test_api_coach_session_trace_returns_events(monkeypatch):
    dashboard.COACH_SESSIONS.clear()
    dashboard.COACH_SESSIONS["sess_trace"] = {
        "session_id": "sess_trace",
        "user_id": "u_trace",
        "vertical": "investor_pitch",
        "pipeline_trace": [
            {"sequence": 0, "name": "session_created", "status": "ok", "ts": 1710000000},
            {"sequence": 1, "name": "stream_chunk_processed", "status": "ok", "ts": 1710000001},
        ],
        "turns": [],
    }

    client = dashboard.app.test_client()
    response = client.get("/api/coach/sessions/sess_trace/trace")
    assert response.status_code == 200
    payload = response.get_json()

    assert payload["session_id"] == "sess_trace"
    assert len(payload["trace"]) == 2
    assert payload["trace"][0]["name"] == "session_created"
