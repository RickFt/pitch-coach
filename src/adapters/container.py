"""Dependency container — single source of truth for adapter instances.

Blueprint routes and domain services obtain their dependencies from here.
This keeps all wiring in one place and makes testing easy (swap adapters).

Usage:
    from src.adapters.container import container
    transcript = container.asr.transcribe(audio_path)
    user = container.user_repo.find_by_email(email)
"""
from __future__ import annotations

from src.adapters.outbound.openai_adapters import OpenAIASRAdapter, OpenAILLMAdapter, OpenAITTSAdapter
from src.adapters.outbound.supabase_repos import SupabaseCoachRepo, SupabaseSampleRepo, SupabaseUserRepo
from src.ports.ai import IASRService, ILLMService, ITTSService
from src.ports.repos import ICoachRepo, ISampleRepo, IUserRepo


class Container:
    """Holds one instance of each adapter — created once at import time."""

    asr:        IASRService  = OpenAIASRAdapter()
    llm:        ILLMService  = OpenAILLMAdapter()
    tts:        ITTSService  = OpenAITTSAdapter()
    user_repo:  IUserRepo    = SupabaseUserRepo()
    coach_repo: ICoachRepo   = SupabaseCoachRepo()
    sample_repo: ISampleRepo = SupabaseSampleRepo()


container = Container()
