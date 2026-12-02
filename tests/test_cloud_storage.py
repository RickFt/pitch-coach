from __future__ import annotations

from pathlib import Path

from src.av_model.cloud_storage import is_s3_uri, parse_s3_uri, resolve_media_path


class _FakeFetcher:
    def __init__(self, out_path: Path) -> None:
        self.out_path = out_path
        self.calls: list[str] = []

    def ensure_local(self, uri: str) -> Path:
        self.calls.append(uri)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text("ok", encoding="utf-8")
        return self.out_path


def test_parse_s3_uri_extracts_bucket_and_key():
    bucket, key = parse_s3_uri("s3://my-bucket/path/to/audio.wav")
    assert bucket == "my-bucket"
    assert key == "path/to/audio.wav"


def test_is_s3_uri_matches_scheme_only():
    assert is_s3_uri("s3://bucket/object") is True
    assert is_s3_uri("https://bucket/object") is False
    assert is_s3_uri("") is False


def test_resolve_media_path_prefers_existing_local(tmp_path):
    local_file = tmp_path / "audio.wav"
    local_file.write_text("data", encoding="utf-8")
    entry = {"audio_path": str(local_file), "audio_cloud_uri": "s3://bkt/a.wav"}

    resolved = resolve_media_path(entry, local_field="audio_path", cloud_field="audio_cloud_uri")
    assert resolved == str(local_file)


def test_resolve_media_path_downloads_when_local_missing(tmp_path):
    target = tmp_path / "cache" / "audio.wav"
    fetcher = _FakeFetcher(target)
    entry = {"audio_path": "missing.wav", "audio_cloud_uri": "s3://bkt/a.wav"}

    resolved = resolve_media_path(
        entry,
        local_field="audio_path",
        cloud_field="audio_cloud_uri",
        fetcher=fetcher,
    )

    assert resolved == str(target)
    assert fetcher.calls == ["s3://bkt/a.wav"]
