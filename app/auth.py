"""
API-key auth dependency for the RAG API.

Checks the X-API-Key header against settings.api_keys (comma-separated,
sourced from the API_KEYS env var). If API_KEYS is empty, auth is
disabled and a warning is logged at import time.
"""
import logging

from fastapi import HTTPException, Header
from fastapi.security.utils import get_authorization_scheme_param

from app.config import settings

logger = logging.getLogger("rag")

_API_KEYS: list[str] | None = None


def _load_api_keys() -> list[str]:
    global _API_KEYS
    if _API_KEYS is None:
        _API_KEYS = [k.strip() for k in settings.api_keys.split(",") if k.strip()]
        if not _API_KEYS:
            logger.warning(
                "API_KEYS is not set — API-key auth is DISABLED. "
                "Set API_KEYS in .env to protect /query and /feedback."
            )
    return _API_KEYS


async def get_api_key(x_api_key: str | None = Header(default=None)) -> str | None:
    """FastAPI dependency: require a valid X-API-Key unless auth is disabled."""
    api_keys = _load_api_keys()
    if not api_keys:
        # Auth disabled
        return None
    if x_api_key is None or x_api_key not in api_keys:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return x_api_key
