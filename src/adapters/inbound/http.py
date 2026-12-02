"""HTTP inbound adapters — thin re-exports of Flask blueprints."""
from src.dashboard.blueprints import (
    admin_bp,
    auth_bp,
    coach_bp,
    data_bp,
    integrations_bp,
    pages_bp,
    training_bp,
)

__all__ = [
    "admin_bp",
    "auth_bp",
    "coach_bp",
    "data_bp",
    "integrations_bp",
    "pages_bp",
    "training_bp",
]
