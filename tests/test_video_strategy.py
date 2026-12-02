from __future__ import annotations

from pathlib import Path

import src.scripts.populate_raw_from_youtube as pipeline


class _DummyProc:
    def __init__(self):
        self.returncode = 0
        self.stdout = ""
        self.stderr = ""


def test_render_coach_video_uses_fixed_box_first_for_project_coach(tmp_path, monkeypatch):
    project_root = tmp_path / "repo"
    avatar = project_root / "data" / "assets" / "coach_base_video.mp4"
    audio = project_root / "data" / "assets" / "coach_audio.wav"
    out = project_root / "results" / "coach_response.mp4"
    avatar.parent.mkdir(parents=True, exist_ok=True)
    audio.parent.mkdir(parents=True, exist_ok=True)
    avatar.write_bytes(b"video")
    audio.write_bytes(b"audio")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).parent.mkdir(parents=True, exist_ok=True)
        Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"ok")
        return _DummyProc()

    monkeypatch.setattr(pipeline, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)

    ok, engine = pipeline._render_coach_video(
        avatar_path=avatar,
        audio_path=audio,
        out_mp4=out,
        contextual_video_path=None,
        lipsync_engine="auto",
        wav2lip_python_cmd="python",
        wav2lip_inference_path=str(project_root / "Wav2Lip" / "inference.py"),
        wav2lip_checkpoint_path=str(project_root / "Wav2Lip" / "checkpoints" / "wav2lip_gan.pth"),
        sadtalker_python_cmd="python",
        sadtalker_inference_path=None,
        ffmpeg_exe="ffmpeg",
    )

    assert ok is True
    assert engine == "wav2lip"
    assert calls
    assert "--box" in calls[0]
    idx = calls[0].index("--box")
    assert calls[0][idx + 1:idx + 5] == ["130", "610", "150", "570"]
    assert "--nosmooth" in calls[0]


def test_render_coach_video_uses_auto_box_for_generic_video(tmp_path, monkeypatch):
    project_root = tmp_path / "repo"
    avatar = project_root / "custom" / "avatar.mp4"
    audio = project_root / "custom" / "audio.wav"
    out = project_root / "results" / "coach_response.mp4"
    avatar.parent.mkdir(parents=True, exist_ok=True)
    audio.parent.mkdir(parents=True, exist_ok=True)
    avatar.write_bytes(b"video")
    audio.write_bytes(b"audio")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).parent.mkdir(parents=True, exist_ok=True)
        Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"ok")
        return _DummyProc()

    monkeypatch.setattr(pipeline, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)

    ok, engine = pipeline._render_coach_video(
        avatar_path=avatar,
        audio_path=audio,
        out_mp4=out,
        contextual_video_path=None,
        lipsync_engine="auto",
        wav2lip_python_cmd="python",
        wav2lip_inference_path=str(project_root / "Wav2Lip" / "inference.py"),
        wav2lip_checkpoint_path=str(project_root / "Wav2Lip" / "checkpoints" / "wav2lip_gan.pth"),
        sadtalker_python_cmd="python",
        sadtalker_inference_path=None,
        ffmpeg_exe="ffmpeg",
    )

    assert ok is True
    assert engine == "wav2lip"
    assert calls
    assert "--auto_box_frames" in calls[0]
    idx = calls[0].index("--auto_box_frames")
    assert calls[0][idx + 1] == "24"
    assert "--box" not in calls[0]



