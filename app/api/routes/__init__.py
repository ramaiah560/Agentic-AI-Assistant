"""HTTP route registration."""

from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.memory import router as memory_router

__all__ = [
    "chat_router",
    "documents_router",
    "health_router",
    "memory_router",
]
