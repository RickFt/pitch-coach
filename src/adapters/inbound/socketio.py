"""SocketIO inbound adapter — thin re-export of the socket handler registry."""
from src.dashboard.socket_handlers import register

__all__ = ["register"]
