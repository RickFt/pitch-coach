"""
Cloud API clients — OpenAI ASR, Chat, TTS.

All calls are synchronous (Flask/threading model).  The module reads
OPENAI_API_KEY from the environment; it raises RuntimeError on first use if
the key is missing rather than at import time, so the rest of the app boots
cleanly even if OpenAI is not yet configured.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────── lazy client construction ──


def _openai_client():
    """Return an openai.OpenAI instance; raises RuntimeError if key is absent."""
    from openai import OpenAI  # noqa: PLC0415  (lazy import to allow graceful boot)

    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key or key.startswith("sk-..."):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env file before running."
        )
    return OpenAI(api_key=key)


# ─────────────────────────────────────────────────────────── config helpers ──


def _chat_model() -> str:
    return os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"


def _whisper_model() -> str:
    return os.environ.get("OPENAI_WHISPER_MODEL", "whisper-1").strip() or "whisper-1"


def _tts_model() -> str:
    return os.environ.get("OPENAI_TTS_MODEL", "tts-1").strip() or "tts-1"


def _tts_voice() -> str:
    return os.environ.get("OPENAI_TTS_VOICE", "alloy").strip() or "alloy"


# ──────────────────────────────────────────────────────────────── ASR ────────

# Module-level cache — avoids reloading weights on every call (each model is ~150 MB+)
_local_whisper_cache: dict = {}


def _get_local_whisper_model():
    """Load (or return cached) faster-whisper model."""
    try:
        from faster_whisper import WhisperModel  # noqa: PLC0415
    except ImportError:
        raise RuntimeError(
            "faster_whisper not installed. Run: pip install faster-whisper"
        )
    size = os.environ.get("LOCAL_WHISPER_MODEL", "small").strip() or "small"
    if size not in _local_whisper_cache:
        log.info("[Whisper-local] loading model=%s …", size)
        # cpu_threads=2 + num_workers=1: caps thread-pool RAM on 512MB Render plan
        _local_whisper_cache[size] = WhisperModel(
            size, device="cpu", compute_type="int8",
            cpu_threads=2, num_workers=1,
        )
    return _local_whisper_cache[size]


# Domain-specific initial prompts to boost recognition of pitch/coaching vocabulary.
_WHISPER_INITIAL_PROMPTS: dict[str, str] = {
    "fr": (
        "Discours en français : pitch de startup, entretien d'embauche, présentation orale, "
        "école de commerce, grand oral. Mots courants : projet, équipe, marché, investisseur, "
        "solution, problème, traction, croissance, chiffre d'affaires, levée de fonds, jury, "
        "concours, HEC, ESSEC, incubateur, oral, présentation, bilan."
    ),
    "en": (
        "Business pitch presentation: startup, team, market, investor, solution, problem, "
        "traction, revenue, growth, fundraising, business school, jury, MBA, coaching."
    ),
    "es": "Presentación de startup: proyecto, equipo, mercado, inversor, solución, crecimiento.",
    "de": "Startup-Präsentation: Projekt, Team, Markt, Investor, Lösung, Wachstum.",
}


def _patch_faster_whisper_pyav_compat() -> None:
    """Tolerate PyAV 19+ which dropped av.open(metadata_errors=...).

    faster-whisper 1.2.1 still passes that kwarg; without a pin on av<19,
    every local transcription crashes before decoding. Patch once at runtime
    so a clean env stays usable even if av 19 slips back in.
    """
    try:
        import faster_whisper.audio as fw_audio
    except Exception:
        return
    if getattr(fw_audio, "_px_av_compat_patched", False):
        return
    orig_open = fw_audio.av.open

    def _open_compat(*args, **kwargs):
        try:
            return orig_open(*args, **kwargs)
        except TypeError as exc:
            if "metadata_errors" not in str(exc):
                raise
            kwargs.pop("metadata_errors", None)
            return orig_open(*args, **kwargs)

    fw_audio.av.open = _open_compat  # type: ignore[assignment]
    fw_audio._px_av_compat_patched = True  # type: ignore[attr-defined]


def transcribe_audio_local(
    audio_path: Path,
    *,
    language: str | None = None,
    initial_prompt: str | None = None,
    _meta: dict | None = None,
) -> str:
    """Transcribe using faster-whisper running 100% locally — no API key, no cost.

    Falls back gracefully: raises RuntimeError only on config issues.
    If _meta is provided, it will be populated with {'language', 'language_probability'}.
    """
    _patch_faster_whisper_pyav_compat()
    model = _get_local_whisper_model()
    log.info(
        "[Whisper-local] transcribing file=%s | lang=%s",
        audio_path.name, language or "auto",
    )
    # beam_size=2: good accuracy/RAM trade-off on small model (still ~2x less RAM than beam_size=5)
    # vad_filter=True skips silence frames, reducing peak allocation further
    segments, info = model.transcribe(
        str(audio_path), language=language,
        beam_size=2, vad_filter=True,
        initial_prompt=initial_prompt or None,
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    log.info(
        "[Whisper-local] detected_lang=%s (prob=%.2f) | words=%d | preview=%r",
        info.language, info.language_probability, len(text.split()), text[:80],
    )
    if _meta is not None:
        _meta['language'] = info.language
        _meta['language_probability'] = info.language_probability
    return text


def transcribe_audio(audio_path: Path, *, language: str | None = None) -> str:
    """Transcribe an audio file via OpenAI Whisper API (cloud).

    Returns the raw transcript string (may be empty if the file is silent).
    Raises RuntimeError on configuration errors, openai.APIError on API failures.
    """
    client = _openai_client()
    model = _whisper_model()
    size_mb = audio_path.stat().st_size / (1024 * 1024)
    log.info("[Whisper] calling OpenAI %s | file=%s | size=%.2fMB | lang=%s", model, audio_path.name, size_mb, language or 'auto')
    kwargs: dict = {"model": model}
    if language:
        kwargs["language"] = language

    with audio_path.open("rb") as audio_file:
        response = client.audio.transcriptions.create(file=audio_file, **kwargs)

    text = str(response.text or "").strip()
    log.info("[Whisper] response words=%d preview=%r", len(text.split()), text[:80])
    return text


def transcribe_audio_multilang(audio_path: Path, language_hint: str | None = None, initial_prompt: str | None = None) -> str:
    """Transcribe audio with smart backend selection.

    WHISPER_BACKEND env var (default: "local"):
      "local"  — faster-whisper on CPU, free, no API key needed
      "openai" — OpenAI cloud Whisper (requires quota)
      "auto"   — try local first, fall back to OpenAI if local fails

    Returns the best transcript string (may be empty on silent audio).
    Raises RuntimeError on unrecoverable errors.
    """
    import re

    # Default: "local" (faster-whisper tiny, lazy-loaded, ~75MB, free).
    # Override with WHISPER_BACKEND=openai in env vars if you have an OpenAI key.
    # Note: startup warm-up is disabled — tiny model loads on first request (~325MB
    # peak total, safe on Render 512MB starter plan).
    backend = os.environ.get("WHISPER_BACKEND", "local").strip().lower() or "local"

    def _score(t: str) -> int:
        return len(re.findall(r"\b\w{3,}\b", t))

    hinted_lang = str(language_hint or "").strip().lower() or None
    if hinted_lang not in {None, "fr", "en", "es", "de", "it", "ja", "zh"}:
        hinted_lang = None

    # Build domain-aware initial prompt: use provided one, or auto-select by language hint.
    # Fall back to French prompt when language is unknown (most common on this platform).
    effective_prompt = initial_prompt
    if not effective_prompt:
        default_lang = os.environ.get("LOCAL_WHISPER_DEFAULT_LANG", "fr").strip().lower() or "fr"
        prompt_lang = hinted_lang or default_lang
        effective_prompt = _WHISPER_INITIAL_PROMPTS.get(prompt_lang) or _WHISPER_INITIAL_PROMPTS.get("fr")

    # ── Local (faster-whisper) ───────────────────────────────────────────────
    if backend in ("local", "auto"):
        try:
            # Single auto-detect pass — Whisper's language identification is accurate.
            # Forcing a language (e.g. "fr") on foreign audio causes hallucinations.
            meta: dict = {}
            text = transcribe_audio_local(audio_path, language=hinted_lang, initial_prompt=effective_prompt, _meta=meta)

            # Low-confidence detection (e.g. very short clips < 5s): retry with
            # LOCAL_WHISPER_DEFAULT_LANG if configured and confidence < 0.45.
            retry_lang = os.environ.get("LOCAL_WHISPER_DEFAULT_LANG", "").strip().lower() or None
            prob = meta.get("language_probability", 1.0)
            if retry_lang and prob < 0.45 and meta.get("language") != retry_lang:
                log.info(
                    "[Whisper-local] low confidence (%.2f) — retrying with default_lang=%s",
                    prob, retry_lang,
                )
                text_fallback = transcribe_audio_local(audio_path, language=retry_lang, initial_prompt=effective_prompt)
                # Keep whichever result has more words
                if len(text_fallback.split()) >= len(text.split()):
                    text = text_fallback

            if text or backend == "local":
                return text
        except RuntimeError:
            raise  # config error (faster_whisper not installed etc.)
        except Exception as exc:
            log.warning("[Whisper-local] failed: %s — %s", type(exc).__name__, exc)
            if backend == "local":
                raise RuntimeError(f"Local Whisper error: {exc}")
            log.info("[Whisper] falling back to OpenAI cloud…")

    # ── OpenAI cloud (fallback or explicit) ─────────────────────────────────
    # Single call with language=None (auto-detect). Whisper cloud auto-detect is
    # reliable enough and halves the API cost vs trying "fr" + None separately.
    try:
        text = transcribe_audio(audio_path, language=hinted_lang)
        return text or ""
    except RuntimeError:
        raise
    except Exception as exc:
        msg = str(exc)
        can_rescue_locally = (
            backend == "openai"
            and any(token in msg.lower() for token in ("insufficient_quota", "quota", "429", "rate limit"))
        )
        if can_rescue_locally:
            log.warning("[Whisper] OpenAI quota/rate-limit error, retrying locally: %s", msg)
            try:
                return transcribe_audio_local(audio_path, language=hinted_lang)
            except Exception as local_exc:
                log.warning("[Whisper-local] rescue after OpenAI failure also failed: %s", local_exc)
        raise RuntimeError(f"OpenAI Whisper API error: {exc}") from exc


# ──────────────────────────────────────────────────────────────── Chat LLM ──


def chat_complete(
    prompt: str,
    *,
    system: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    model: str | None = None,
) -> str:
    """Single-turn chat completion.  Returns the assistant message text."""
    client = _openai_client()
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model or _chat_model(),
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return str(response.choices[0].message.content or "").strip()


def chat_complete_multi(
    messages: list[dict],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    model: str | None = None,
) -> str:
    """Multi-turn chat completion.  messages is a list of {role, content} dicts."""
    client = _openai_client()
    response = client.chat.completions.create(
        model=model or _chat_model(),
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return str(response.choices[0].message.content or "").strip()


# ──────────────────────────────────────────────────────────────── TTS ────────


def synthesize_speech(text: str, out_path: Path) -> None:
    """Synthesize speech via OpenAI TTS and write a WAV/MP3 to out_path.

    The file format is inferred from out_path's extension (.mp3 | .wav | .opus).
    Defaults to mp3 if the extension is unrecognised.
    """
    client = _openai_client()
    ext = out_path.suffix.lower().lstrip(".")
    fmt = ext if ext in {"mp3", "opus", "aac", "flac", "wav", "pcm"} else "mp3"

    response = client.audio.speech.create(
        model=_tts_model(),
        voice=_tts_voice(),
        input=text,
        response_format=fmt,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    response.stream_to_file(str(out_path))


# ──────────────────────────────────────────────────────────── health probe ──


def probe_openai() -> dict:
    """Return a health-check dict for the integration registry."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key or key.startswith("sk-..."):
        return {"status": "misconfigured", "detail": "OPENAI_API_KEY not set"}

    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)
        # Lightweight endpoint — list first model, no tokens consumed.
        models = client.models.list()
        names = [m.id for m in models.data[:3]]
        return {"status": "healthy", "sample_models": names}
    except Exception as exc:
        return {"status": "unavailable", "detail": str(exc)[:200]}
