"""Shared Flask extension instances — initialised without an app,
then wired via init_app() inside create_app()."""

import os
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_socketio import SocketIO

socketio = SocketIO()

limiter = Limiter(
    get_remote_address,
    default_limits=[],          # no global limit; applied per-route only
    storage_uri="memory://",
)
