"""Ports — abstract interfaces for persistence (users, coach sessions, samples).

Adapters in src/adapters/outbound/ implement these protocols.
"""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable


@runtime_checkable
class IUserRepo(Protocol):
    """User account persistence."""

    def find_by_email(self, email: str) -> Optional[dict]:
        ...

    def find_by_id(self, user_id: str) -> Optional[dict]:
        ...

    def create(self, email: str, password_hash: str, full_name: str, plan: str = "free") -> dict:
        ...

    def update_password(self, user_id: str, new_hash: str) -> None:
        ...


@runtime_checkable
class ICoachRepo(Protocol):
    """Coach session persistence (upsert/fetch per user)."""

    def save(self, session: dict) -> None:
        """Persist or update a session dict (must contain 'session_id')."""
        ...

    def load(self, session_id: str) -> Optional[dict]:
        ...

    def list_for_user(self, user_id: str, limit: int = 50) -> list[dict]:
        ...

    def finalize(self, session_id: str, summary: dict, scores: dict) -> None:
        ...


@runtime_checkable
class ISampleRepo(Protocol):
    """Pitch sample read access."""

    def list_samples(self, limit: int = 500) -> list[dict]:
        ...

    def get_sample(self, sample_id: str) -> Optional[dict]:
        ...
