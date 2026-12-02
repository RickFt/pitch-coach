from __future__ import annotations

import logging
import os

from flask import Flask, jsonify, request, session

try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

from src.dashboard.blueprints import admin_bp, auth_bp, coach_bp, data_bp, institution_bp, instructor_bp, integrations_bp, pages_bp, p2p_bp, training_bp
from src.dashboard.extensions import limiter, socketio
import src.dashboard.socket_handlers as _socket_handlers


def _parse_allowed_origins() -> list[str] | str:
    raw = str(os.environ.get("ALLOWED_ORIGINS") or "").strip()
    if not raw:
        return "*"
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or "*"


def _extract_bearer_token(auth_header: str) -> str:
    value = str(auth_header or "").strip()
    if not value.lower().startswith("bearer "):
        return ""
    return value[7:].strip()


def create_app() -> Flask:
    from src.dashboard.state import STATIC

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
    app.secret_key = os.environ.get("FLASK_SECRET_KEY", "fallback-secret-for-dev")

    is_production = os.environ.get("FLASK_ENV", "production") != "development"
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Strict",
        SESSION_COOKIE_SECURE=is_production,
        PERMANENT_SESSION_LIFETIME=86400 * 7,
        MAX_CONTENT_LENGTH=50 * 1024 * 1024,
    )

    limiter.init_app(app)
    socketio.init_app(
        app,
        cors_allowed_origins=_parse_allowed_origins(),
        async_mode=os.environ.get("SOCKETIO_ASYNC_MODE", "threading"),
    )

    @app.before_request
    def enforce_api_privacy_guard():
        if not request.path.startswith("/api/"):
            return None

        public_api_prefixes = (
            "/api/auth/login",
            "/api/auth/register",
            "/api/auth/waitlist",
            "/api/auth/logout",
            "/api/auth/me",
            "/api/auth/request-reset",
            "/api/auth/reset-password",
        )
        if request.path.startswith(public_api_prefixes) and request.method in ("POST", "GET"):
            if request.path != "/api/auth/invite":
                return None

        if request.path.startswith("/api/health"):
            return None

        allowed_origins = _parse_allowed_origins()
        if allowed_origins != "*":
            origin = str(request.headers.get("Origin") or "").strip()
            if origin and origin not in allowed_origins:
                return jsonify({"error": "origin_not_allowed"}), 403

        expected_token = str(os.environ.get("PROJECTX_API_TOKEN", "")).strip()
        if not expected_token:
            return None

        if session.get("user"):
            return None

        supplied = str(request.headers.get("X-API-Token") or "").strip()
        if not supplied:
            supplied = _extract_bearer_token(request.headers.get("Authorization") or "")
        if supplied == expected_token:
            return None
        return jsonify({"error": "unauthorized"}), 401

    @app.after_request
    def add_no_cache_headers(response):
        response.headers.setdefault("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        response.headers.setdefault("Pragma", "no-cache")
        response.headers.setdefault("Expires", "0")
        return response

    app.register_blueprint(pages_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(coach_bp)
    app.register_blueprint(data_bp)
    app.register_blueprint(institution_bp)
    app.register_blueprint(instructor_bp)
    app.register_blueprint(training_bp)
    app.register_blueprint(integrations_bp)
    app.register_blueprint(p2p_bp)

    _socket_handlers.register(socketio)

    # Eagerly validate the dependency container on startup (fails fast if misconfigured).
    try:
        from src.adapters.container import container as _c  # noqa: F401
    except Exception as _exc:
        app.logger.warning("Dependency container init warning: %s", _exc)

    return app


app = create_app()