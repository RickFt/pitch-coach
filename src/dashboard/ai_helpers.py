"""Audio / ASR / LLM / TTS helpers shared across multiple blueprints.

All functions are pure utilities with no Flask context dependency — safe to
import from any blueprint or background thread.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import src.api_clients as _api
from src.dashboard.state import WHISPER_MAX_BYTES


# ── Audio conversion ──────────────────────────────────────────────────────────

def _ensure_wav(audio_path: Path) -> tuple[Path, bool]:
    """Convert non-WAV audio (webm/ogg/mp4) to 16 kHz mono WAV.

    Returns (wav_path, was_converted). Caller must delete tmp file when True.
    """
    if audio_path.suffix.lower() in (".wav",):
        return audio_path, False
    import subprocess
    wav_path = audio_path.with_suffix(".whisper_tmp.wav")
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", str(audio_path),
         "-ar", "16000", "-ac", "1", "-f", "wav", str(wav_path)],
        timeout=60, capture_output=True,
    )
    if result.returncode != 0 or not wav_path.exists():
        raise RuntimeError(
            f"ffmpeg conversion failed (rc={result.returncode}): "
            f"{result.stderr.decode('utf-8', errors='replace')[:300]}"
        )
    return wav_path, True


def _transcribe_coach_turn(audio_path: Path) -> str:
    wav_path, converted = _ensure_wav(audio_path)
    try:
        return _api.transcribe_audio_multilang(wav_path)
    finally:
        if converted and wav_path.exists():
            wav_path.unlink(missing_ok=True)


def _transcribe_coach_chunk(audio_path: Path) -> str:
    wav_path, converted = _ensure_wav(audio_path)
    try:
        return _api.transcribe_audio_multilang(wav_path)
    finally:
        if converted and wav_path.exists():
            wav_path.unlink(missing_ok=True)


def _transcribe_media_for_analysis(audio_path: Path) -> str:
    if audio_path.stat().st_size > WHISPER_MAX_BYTES:
        raise ValueError(
            f"audio_too_large: {audio_path.stat().st_size // (1024*1024)}MB > 25MB limit"
        )
    return _api.transcribe_audio_multilang(audio_path)


def _whisper_error_response(exc: Exception, source: str) -> tuple:
    msg = str(exc)
    if "insufficient_quota" in msg or "429" in msg or "quota" in msg.lower():
        warning = (
            "Quota OpenAI dépassé (erreur 429). Recharge ton compte sur "
            "platform.openai.com → Billing, ou colle directement la transcription texte ci-dessous."
        )
    elif "OPENAI_API_KEY" in msg or "not set" in msg:
        warning = "OPENAI_API_KEY non configurée. Ajoute-la dans ton fichier .env, ou colle la transcription texte ci-dessous."
    else:
        warning = f"Service de transcription indisponible : {msg[:200]}. Colle la transcription texte ci-dessous."
    return {
        "source": source,
        "transcript_empty": True,
        "quality_warning": warning,
        "vertical_score": None,
        "substance_score": None,
        "dimensions": {},
        "feedback": {},
        "transcript_stats": {"total_words": 0, "lexical_diversity_pct": 0, "filler_ratio_pct": 0},
    }, 200


# ── Transcript quality ────────────────────────────────────────────────────────

def _basic_transcript_cleanup(text: str) -> str:
    cleaned = str(text or "")
    cleaned = cleaned.replace("’", "'")
    cleaned = re.sub(r"\s+([,;:.!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:.!?])([^\s])", r"\1 \2", cleaned)
    cleaned = re.sub(r"\b([A-Za-zÀ-ÖØ-öø-ÿ]{1,25})\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _token_set_for_overlap(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", str(text or "").lower()))


def _numbers_signature(text: str) -> list[str]:
    return re.findall(r"\b\d+(?:[.,]\d+)?\b", str(text or ""))


def _acronym_signature(text: str) -> list[str]:
    return re.findall(r"\b[A-Z]{2,10}\b", str(text or ""))


def _is_correction_safe(original: str, corrected: str) -> bool:
    original = str(original or "").strip()
    corrected = str(corrected or "").strip()
    if not original or not corrected:
        return False

    raw_nums = _numbers_signature(original)
    new_nums = _numbers_signature(corrected)
    if raw_nums:
        raw_set, new_set = set(raw_nums), set(new_nums)
        unseen = [n for n in new_nums if n not in raw_set]
        if unseen:
            return False
        kept = sum(1 for n in raw_nums if n in new_set)
        if kept / max(1, len(raw_nums)) < 0.6:
            return False

    raw_acronyms = _acronym_signature(original)
    if raw_acronyms:
        new_acronyms = set(_acronym_signature(corrected))
        kept = sum(1 for tok in raw_acronyms if tok in new_acronyms)
        if kept / max(1, len(raw_acronyms)) < 0.5:
            return False

    raw_tokens = _token_set_for_overlap(original)
    new_tokens = _token_set_for_overlap(corrected)
    if raw_tokens and new_tokens:
        overlap = len(raw_tokens & new_tokens) / max(1, len(raw_tokens | new_tokens))
        raw_words = re.findall(r"\b\w+\b", original)
        # For long transcripts, allow stronger lexical changes while preserving meaning.
        min_overlap = 0.22 if len(raw_words) >= 90 else 0.34
        if overlap < min_overlap:
            return False

    raw_wc = len(re.findall(r"\b\w+\b", original))
    new_wc = len(re.findall(r"\b\w+\b", corrected))
    if raw_wc:
        ratio = new_wc / max(1, raw_wc)
        if ratio < 0.55 or ratio > 1.8:
            return False

    return True


def _split_for_llm_correction(text: str, chunk_words: int = 120) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []

    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", raw) if p.strip()]
    if len(parts) <= 1:
        words = raw.split()
        if len(words) <= chunk_words:
            return [raw]
        out = []
        for idx in range(0, len(words), chunk_words):
            out.append(" ".join(words[idx: idx + chunk_words]).strip())
        return [p for p in out if p]

    chunks: list[str] = []
    current: list[str] = []
    current_wc = 0
    for sentence in parts:
        wc = len(sentence.split())
        if current and current_wc + wc > chunk_words:
            chunks.append(" ".join(current).strip())
            current = [sentence]
            current_wc = wc
        else:
            current.append(sentence)
            current_wc += wc
    if current:
        chunks.append(" ".join(current).strip())
    return [p for p in chunks if p]


def _transcript_quality_report(text: str) -> dict:
    raw = str(text or "")
    words = re.findall(r"\b\w+\b", raw)
    word_count = len(words)

    latin_re = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
    alpha_chars = [c for c in raw if c.isalpha()]
    non_latin = sum(1 for c in alpha_chars if not latin_re.match(c))
    non_latin_ratio = (non_latin / len(alpha_chars)) if alpha_chars else 0.0

    replacement_chars = raw.count("�")
    replacement_ratio = replacement_chars / max(1, len(raw))

    suspicious, reasons = False, []
    if word_count < 20:
        suspicious = True; reasons.append("too_few_words")
    if non_latin_ratio > 0.12:
        suspicious = True; reasons.append("mixed_script_high")
    if replacement_ratio > 0.005:
        suspicious = True; reasons.append("replacement_characters_detected")

    return {
        "word_count": word_count,
        "non_latin_ratio": round(non_latin_ratio, 3),
        "replacement_ratio": round(replacement_ratio, 3),
        "is_suspicious": suspicious,
        "reasons": reasons,
    }


def _transcript_quality_score(text: str) -> float:
    report = _transcript_quality_report(text)
    words = re.findall(r"\b\w+\b", str(text or "").lower())
    fr_en_stop = {
        "the", "and", "to", "of", "in", "for", "with", "that", "we", "is", "are",
        "le", "la", "les", "des", "de", "du", "et", "pour", "avec", "que", "nous", "est",
    }
    stop_hits = sum(1 for w in words if w in fr_en_stop)
    return (
        report["word_count"]
        + 2.0 * stop_hits
        - 120.0 * float(report["non_latin_ratio"])
        - 250.0 * float(report["replacement_ratio"])
    )


def _speech_quality_payload(text: str, *, live_chunk: bool = False) -> dict:
    raw = str(text or "").strip()
    report = _transcript_quality_report(raw)
    words = re.findall(r"\b\w+\b", raw.lower())

    one_char_ratio = sum(1 for w in words if len(w) == 1) / max(1, len(words))
    repeated_hits = sum(
        1 for i in range(1, len(words))
        if words[i] == words[i - 1] and len(words[i]) <= 4
    )

    alerts: list[str] = []
    reasons = set(report.get("reasons") or [])
    if "replacement_characters_detected" in reasons:
        alerts.append("Audio dégradé détecté. Vérifie le micro et réduis le bruit ambiant.")
    if "mixed_script_high" in reasons:
        alerts.append("Transcription instable. Parle plus lentement et articule les mots clés.")
    if live_chunk:
        if report["word_count"] < 3:
            alerts.append("Chunk très court. Fais des phrases un peu plus longues avant pause.")
    else:
        if report["word_count"] < 35:
            alerts.append("Réponse courte. Ajoute plus de contexte et un chiffre concret.")
    if one_char_ratio > 0.22:
        alerts.append("Beaucoup de fragments courts détectés. Articule davantage chaque mot clé.")
    if repeated_hits >= 3:
        alerts.append("Répétitions détectées. Ralentis légèrement et pose les phrases.")
    alerts = alerts[:3]

    score = 100
    score -= int(min(40, report["replacement_ratio"] * 4000))
    score -= int(min(30, report["non_latin_ratio"] * 200))
    score -= int(min(20, one_char_ratio * 100))
    score -= min(10, repeated_hits * 2)
    score = max(0, min(100, score))

    return {
        "articulation_score": score,
        "quality": report,
        "one_char_ratio": round(one_char_ratio, 3),
        "repeated_token_hits": repeated_hits,
        "alerts": alerts,
    }


def _smart_correct_transcript(text: str, *, use_llm: bool = True) -> tuple[str, str | None]:
    raw = str(text or "").strip()
    if not raw:
        return "", None

    cleaned = _basic_transcript_cleanup(raw)
    method: str | None = "heuristic_cleanup" if cleaned != raw else None

    if not use_llm:
        return cleaned, method

    words = re.findall(r"\b\w+\b", cleaned)
    if len(words) < 10:
        return cleaned, method

    if str(os.environ.get("TRANSCRIPT_SMART_CORRECTION", "1")).strip().lower() in {"0", "false", "no", "off"}:
        return cleaned, method

    prompt_head = (
        "Tu es un correcteur de transcription ASR FR/EN (franglish).\n"
        "Corrige uniquement les mots mal reconnus pour produire une phrase naturelle et logique.\n"
        "Contraintes strictes:\n"
        "- Ne change pas le sens.\n"
        "- N'ajoute aucune information nouvelle.\n"
        "- Conserve les nombres, %, montants, noms propres et acronymes.\n"
        "- Garde les phrases dans le meme ordre.\n"
        "- Rends seulement le texte corrigé, sans commentaire.\n"
    )

    # Long responses are corrected by chunks to avoid semantic drift/truncation.
    if len(words) >= 90:
        chunks = _split_for_llm_correction(cleaned, chunk_words=120)
        if not chunks:
            return cleaned, method
        corrected_chunks: list[str] = []
        changed = False
        for chunk in chunks:
            prompt = prompt_head + f"Transcription brute:\n{chunk}"
            try:
                corrected_chunk = _api.chat_complete(prompt, temperature=0.05, max_tokens=380)
            except Exception:
                corrected_chunks.append(chunk)
                continue
            corrected_chunk = _basic_transcript_cleanup(corrected_chunk)
            if corrected_chunk and _is_correction_safe(chunk, corrected_chunk):
                corrected_chunks.append(corrected_chunk)
                if corrected_chunk != chunk:
                    changed = True
            else:
                corrected_chunks.append(chunk)

        corrected = _basic_transcript_cleanup(" ".join(corrected_chunks))
        if corrected and _is_correction_safe(cleaned, corrected):
            return (corrected, "ollama_smart_correction_chunked") if changed else (cleaned, method)
        return cleaned, method

    prompt = prompt_head + f"Transcription brute:\n{cleaned}"
    try:
        corrected = _api.chat_complete(prompt, temperature=0.05, max_tokens=700)
    except Exception:
        return cleaned, method

    corrected = _basic_transcript_cleanup(corrected)
    if not corrected:
        return cleaned, method
    if not _is_correction_safe(cleaned, corrected):
        return cleaned, method

    return (cleaned, method) if corrected == cleaned else (corrected, "ollama_smart_correction")


# ── LLM / TTS ─────────────────────────────────────────────────────────────────

def _iter_ollama_stream_tokens(prompt: str, model: str, timeout_sec: int = 25):
    """Stream tokens via OpenAI Chat API (replaces Ollama streaming)."""
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key or key.startswith("sk-..."):
        yield "[LLM non configuré — OPENAI_API_KEY manquant]"
        return
    client = OpenAI(api_key=key)
    chat_model = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    try:
        stream = client.chat.completions.create(
            model=chat_model,
            messages=[{"role": "user", "content": prompt[:12000]}],
            temperature=0.25,
            max_tokens=512,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta
    except Exception as exc:
        yield f"[LLM error: {exc}]"


def _ollama_generate_text(prompt: str, model: str = "", timeout_sec: int = 10) -> str:
    try:
        return _api.chat_complete(prompt, temperature=0.05, max_tokens=512)
    except Exception as exc:
        return f"[LLM error: {exc}]"


def _synthesize_piper_chunk(text: str, out_wav: Path) -> tuple[bool, str | None]:
    """Synthesize speech via OpenAI TTS API (replaces Piper)."""
    text = text[:4096]
    if not text.strip():
        return False, "empty_text"
    mp3_path = out_wav.with_suffix(".mp3")
    try:
        _api.synthesize_speech(text, mp3_path)
        if not mp3_path.exists() or mp3_path.stat().st_size <= 64:
            return False, "openai_tts_empty_output"
        mp3_path.rename(out_wav)
        return True, None
    except Exception as exc:
        return False, str(exc)
