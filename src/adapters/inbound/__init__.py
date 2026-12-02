"""Inbound adapters — HTTP and SocketIO boundaries.

The Flask blueprints in ``src.dashboard.blueprints`` *are* the inbound adapters
in the hexagonal architecture. This package re-exports them so they can be
referenced from the canonical adapters tree:

    from src.adapters.inbound.http import (
        pages_bp, auth_bp, admin_bp, coach_bp,
        data_bp, training_bp, integrations_bp,
    )
    from src.adapters.inbound.socketio import register as register_socket_handlers
"""
