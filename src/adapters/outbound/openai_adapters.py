"""Outbound adapter: OpenAI ASR + LLM + TTS — implements src.ports.ai protocols."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator


# ── ASR (Whisper) ─────────────────────────────────────────────────────────────

class OpenAIASRAdapter:
    """Implements IASRService using OpenAI Whisper API via faster-whisper fallback."""

    def transcribe(self, audio_path: Path) -> str:
        from src.dashboard.ai_helpers import _transcribe_coach_turn
        return _transcribe_coach_turn(audio_path)

    def transcribe_chunk(self, audio_path: Path) -> str:
        from src.dashboard.ai_helpers import _transcribe_coach_chunk
        return _transcribe_coach_chunk(audio_path)


# ── LLM (OpenAI Chat) ─────────────────────────────────────────────────────────

class OpenAILLMAdapter:
    """Implements ILLMService using OpenAI Chat Completions API."""

    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.25) -> str:
        from src.dashboard.ai_helpers import _ollama_generate_text
        return _ollama_generate_text(prompt, max_tokens=max_tokens)

    def stream_tokens(self, prompt: str, *, max_tokens: int = 512) -> Iterator[str]:
        from src.dashboard.ai_helpers import _iter_ollama_stream_tokens
        yield from _iter_ollama_stream_tokens(prompt, model="", timeout_sec=25)

    def chat_complete_multi(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.25,
        max_tokens: int = 512,
    ) -> str:
        from openai import OpenAI
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key or key.startswith("sk-..."):
            return "[LLM non configuré — OPENAI_API_KEY manquant]"
        model = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        client = OpenAI(api_key=key)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:
            return f"[LLM error: {exc}]"


# ── TTS (OpenAI) ──────────────────────────────────────────────────────────────

class OpenAITTSAdapter:
    """Implements ITTSService using OpenAI TTS API."""

    def synthesize(self, text: str, out_path: Path) -> tuple[bool, str | None]:
        from src.dashboard.ai_helpers import _synthesize_piper_chunk
        return _synthesize_piper_chunk(text, out_path)
