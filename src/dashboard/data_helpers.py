"""Data-access helpers: sample/log iteration, media resolution, cache management.

Shared by blueprints/data.py, blueprints/coach.py, and blueprints/training.py.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
from functools import lru_cache
from pathlib import Path

import src.dashboard.state as _state
from src.av_model.cloud_storage import S3CacheFetcher, S3ClientConfig, is_s3_uri

ROOT = _state.ROOT
DATA = _state.DATA


# ── Sample / log iteration ────────────────────────────────────────────────────

def _iter_samples() -> list[dict]:
    """Walk data/raw_*/ and collect every *.sample.json (cached 15 s)."""
    now = time.time()
    if (now - float(_state._SAMPLES_CACHE.get("ts") or 0.0)) < _state._SAMPLES_CACHE_TTL_SEC:
        return list(_state._SAMPLES_CACHE.get("data") or [])

    _path_exists_cached.cache_clear()
    samples = []
    for sample_file in sorted(DATA.rglob("*.sample.json")):
        try:
            obj = json.loads(sample_file.read_text(encoding="utf-8"))
            obj["_file"]       = str(sample_file.relative_to(ROOT).as_posix())
            obj["_created_ts"] = sample_file.stat().st_mtime
            parts = sample_file.relative_to(DATA).parts
            obj["_run"] = parts[0] if parts else "unknown"
            has_video, has_audio = _coach_media_flags(obj)
            obj["_has_coach_video"] = has_video
            obj["_has_coach_audio"] = has_audio
            samples.append(obj)
        except Exception as exc:
            print(f"[warn] could not parse {sample_file}: {exc}")

    _state._SAMPLES_CACHE["ts"]   = now
    _state._SAMPLES_CACHE["data"] = samples
    return samples


def _iter_logs() -> list[dict]:
    """Read all *.jsonl log files from data/sources/ (cached 10 s)."""
    now = time.time()
    if (now - float(_state._LOGS_CACHE.get("ts") or 0.0)) < _state._LOGS_CACHE_TTL_SEC:
        return list(_state._LOGS_CACHE.get("data") or [])

    logs: list[dict] = []
    sources = DATA / "sources"
    if sources.exists():
        for jl in sorted(sources.glob("*.jsonl")):
            run_name = jl.stem
            for line in jl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    obj.setdefault("run", run_name)
                    logs.append(obj)
                except Exception:
                    pass

    _state._LOGS_CACHE["ts"]   = now
    _state._LOGS_CACHE["data"] = logs
    return logs


def _latest_samples(samples: list[dict]) -> list[dict]:
    """Keep best artifact per sample_id, prioritising entries with coach media."""
    latest_by_id: dict[str, dict] = {}

    def _rank(s: dict) -> tuple[int, int, float]:
        hv, ha = _coach_media_flags(s)
        return (1 if hv else 0, 1 if ha else 0, s.get("_created_ts") or 0)

    for s in samples:
        sid = s.get("sample_id")
        if not sid:
            continue
        if latest_by_id.get(sid) is None or _rank(s) > _rank(latest_by_id[sid]):
            latest_by_id[sid] = s

    return sorted(
        latest_by_id.values(),
        key=lambda s: (
            1 if _coach_media_flags(s)[0] else 0,
            1 if _coach_media_flags(s)[1] else 0,
            s.get("_created_ts") or 0,
        ),
        reverse=True,
    )


# ── Media helpers ─────────────────────────────────────────────────────────────

def _coach_media_flags(sample: dict) -> tuple[bool, bool]:
    if "_has_coach_video" in sample and "_has_coach_audio" in sample:
        return bool(sample["_has_coach_video"]), bool(sample["_has_coach_audio"])
    af = sample.get("agent_feedback") or {}
    return (
        _path_exists_in_workspace(af.get("coach_response_path") or sample.get("coach_response_path")),
        _path_exists_in_workspace(af.get("coach_audio_path") or sample.get("coach_audio_path")),
    )


def _guess_media_mime(path_str: str, default_mime: str) -> str:
    suffix = Path(str(path_str or "")).suffix.lower()
    return {
        ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
        ".ogg": "audio/ogg", ".oga": "audio/ogg",
        ".webm": "audio/webm" if default_mime.startswith("audio/") else "video/webm",
        ".mp4": "video/mp4", ".m4v": "video/mp4",
        ".mov": "video/quicktime", ".avi": "video/x-msvideo",
    }.get(suffix, default_mime)


def _to_media_ref(path_str: str | None, default_mime: str) -> dict | None:
    raw = str(path_str or "").strip()
    if not raw:
        return None
    if is_s3_uri(raw):
        return {
            "url": f"/media_cloud?uri={urllib.parse.quote(raw, safe='')}",
            "mimeType": _guess_media_mime(raw, default_mime),
            "filename": Path(raw).name,
            "path": raw,
        }
    rel = raw.replace("\\", "/")
    if rel.startswith("data/"):
        rel = rel[5:]
    return {
        "url": f"/media/{rel}",
        "mimeType": _guess_media_mime(rel, default_mime),
        "filename": Path(rel).name,
        "path": raw,
    }


def _path_exists_in_workspace(path_value: str | None) -> bool:
    if not path_value:
        return False
    return _path_exists_cached(str(path_value).strip().replace("\\", "/"))


@lru_cache(maxsize=16384)
def _path_exists_cached(raw: str) -> bool:
    if is_s3_uri(raw):
        return True
    candidates: list[Path] = []
    p = Path(raw)
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(ROOT / raw)
        candidates.append(DATA / raw)
        if raw.startswith("data/"):
            candidates.append(ROOT / raw[len("data/"):])
    for candidate in candidates:
        try:
            if candidate.exists():
                return True
        except OSError:
            continue
    return False


def _media_cloud_fetcher() -> S3CacheFetcher:
    if _state._MEDIA_CLOUD_FETCHER is not None:
        return _state._MEDIA_CLOUD_FETCHER
    cache_dir = Path(os.environ.get("PX_MEDIA_CACHE_DIR") or DATA / "cache" / "frontend_media")
    _state._MEDIA_CLOUD_FETCHER = S3CacheFetcher(
        cache_dir=cache_dir,
        config=S3ClientConfig.from_env(),
    )
    return _state._MEDIA_CLOUD_FETCHER


# ── Engine normalisation ──────────────────────────────────────────────────────

def _normalize_tts_engine(engine: str | None) -> str:
    v = (engine or "none").strip().lower()
    if v in {"", "n/a", "none", "disabled"}:
        return "none"
    if v.startswith("edge_tts"):   return "edge_tts"
    if "coqui"   in v:             return "coqui"
    if "piper"   in v:             return "piper"
    if "sapi"    in v:             return "windows_sapi"
    if v == "tone_fallback":       return "tone_fallback"
    return v


def _normalize_video_engine(engine: str | None) -> str:
    v = (engine or "none").strip().lower()
    if v in {"", "n/a", "none", "disabled"}:
        return "none"
    if v.startswith("ffmpeg_source_video"):            return "ffmpeg_source_video"
    if v.startswith("ffmpeg_avatar") or v == "ffmpeg_black_video": return "ffmpeg_avatar_animated"
    if v.startswith("ffmpeg"):                         return "ffmpeg"
    if "wav2lip"   in v:                               return "wav2lip"
    if "sadtalker" in v:                               return "sadtalker"
    return v


def _is_spoken_tts(engine: str | None) -> bool:
    return _normalize_tts_engine(engine) not in {"none", "tone_fallback"}


# ── Manifest / quality helpers ────────────────────────────────────────────────

def _load_json_file(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _extract_run_name(source_video: str) -> str | None:
    if not source_video:
        return None
    m = re.search(r"/(raw_[^/]+)/", source_video.replace("\\", "/"))
    return m.group(1) if m else None


def _collect_quality_reports() -> list[dict]:
    candidates = [
        "eval_run1_vs_run2.json", "eval_prod_run_v2.json", "eval_prod_run.json",
        "eval_tune30a.json", "eval_tune30b.json",
        "eval_tune12.json", "eval_tune12b.json", "eval_grid_6s.json",
    ]
    reports: list[dict] = []
    for name in candidates:
        payload = _load_json_file(ROOT / "results" / name)
        if not payload:
            continue
        best = payload.get("best")
        if not isinstance(best, dict):
            continue
        source_video = str(best.get("source_video") or "")
        reports.append({
            "name": name,
            "path": str((ROOT / "results" / name).relative_to(ROOT).as_posix()),
            "confidence": best.get("confidence"),
            "offset": best.get("offset"),
            "min_dist": best.get("min_dist"),
            "source_video": source_video,
            "source_run": _extract_run_name(source_video),
        })
    reports.sort(key=lambda r: float(r.get("confidence") or -9999.0), reverse=True)
    return reports


def _load_manifest_info() -> dict:
    base = ROOT / "data" / "manifests"
    info: dict = {"train": 0, "val": 0, "test": 0, "status": "ok", "warnings": []}
    for split in ("train", "val", "test"):
        mf = base / f"{split}.jsonl"
        if mf.exists():
            info[split] = sum(1 for _ in mf.open("r").readlines())
    if info["train"] == 0:
        info["status"] = "critical"
        info["warnings"].append("Train manifest is empty")
    if info["val"] == 0:
        info["warnings"].append("No validation data")
    if info["test"] == 0:
        info["warnings"].append("No test data")
    return info


def _sample_by_id(sample_id: str) -> dict | None:
    if not sample_id:
        return None
    for s in _iter_samples():
        if s.get("sample_id") == sample_id:
            return s
    return None
