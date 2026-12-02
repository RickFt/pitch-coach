"""Ports — abstract interfaces for ASR, LLM and TTS.

Adapters in src/adapters/outbound/ implement these protocols.
The domain and blueprints only depend on these abstractions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Protocol, runtime_checkable


@runtime_checkable
class IASRService(Protocol):
    """Speech-to-text for one audio file."""

    def transcribe(self, audio_path: Path) -> str:
        """Return full transcript for the given audio file."""
        ...

    def transcribe_chunk(self, audio_path: Path) -> str:
        """Return partial transcript for a short streaming chunk."""
        ...


@runtime_checkable
class ILLMService(Protocol):
    """Large-language-model text generation."""

    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.25) -> str:
        """Return a complete text response."""
        ...

    def stream_tokens(self, prompt: str, *, max_tokens: int = 512) -> Iterator[str]:
        """Yield response tokens one-by-one (for streaming endpoints)."""
        ...

    def chat_complete_multi(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.25,
        max_tokens: int = 512,
    ) -> str:
        """Return a complete response given a multi-turn messages list."""
        ...


@runtime_checkable
class ITTSService(Protocol):
    """Text-to-speech synthesis."""

    def synthesize(self, text: str, out_path: Path) -> tuple[bool, str | None]:
        """Write speech to *out_path*. Returns (ok, error_or_None)."""
        ...
