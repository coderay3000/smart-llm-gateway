from dataclasses import dataclass
import hashlib
import hmac

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

bearer_scheme = HTTPBearer(auto_error=False)
api_key_header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass
class AuthenticatedClient:
    client_id: str
    key_hash_prefix: str


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def parse_api_keys(raw_config: str) -> dict[str, str]:
    """Parses 'client1:key1,client2:key2' into {client_id: sha256_hex}."""
    parsed: dict[str, str] = {}
    if not raw_config:
        return parsed

    for idx, entry in enumerate(raw_config.split(","), start=1):
        item = entry.strip()
        if not item:
            continue
        if ":" in item:
            client_id, secret = item.split(":", 1)
            client_id = client_id.strip() or f"client_{idx}"
            secret = secret.strip()
        else:
            client_id = f"client_{idx}"
            secret = item
        if secret:
            parsed[client_id] = hash_api_key(secret)
    return parsed


def verify_api_key(
    raw_key: str,
    hashed_keys: dict[str, str],
) -> AuthenticatedClient | None:
    candidate_hash = hash_api_key(raw_key)
    matched_client: str | None = None

    for client_id, stored_hash in hashed_keys.items():
        if hmac.compare_digest(candidate_hash, stored_hash):
            matched_client = client_id

    if matched_client is None:
        return None
    return AuthenticatedClient(
        client_id=matched_client,
        key_hash_prefix=candidate_hash[:8],
    )


async def require_api_key(
    request: Request,
    bearer: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    x_api_key: str | None = Security(api_key_header_scheme),
) -> AuthenticatedClient:
    settings = request.app.state.settings
    if not settings.auth_enabled:
        return AuthenticatedClient(client_id="anonymous", key_hash_prefix="disabled")

    hashed_keys: dict[str, str] = request.app.state.hashed_api_keys
    if not hashed_keys:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway API keys are not configured",
        )

    raw_key = None
    if bearer and bearer.scheme.lower() == "bearer":
        raw_key = bearer.credentials
    elif x_api_key:
        raw_key = x_api_key

    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Pass Authorization: Bearer <key> or X-API-Key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    client = verify_api_key(raw_key, hashed_keys)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return client