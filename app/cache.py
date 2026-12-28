import hashlib
import json


def build_cache_key(payload: dict, namespace: str = "gw:cache:v1") -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


class RedisCache:
    def __init__(self, redis_client, ttl_seconds: int = 3600):
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds

    async def get(self, key: str) -> dict | None:
        if self.redis is None:
            return None
        try:
            raw = await self.redis.get(key)
            if not raw:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return json.loads(raw)
        except Exception:
            return None

    async def set(self, key: str, value: dict, ttl_seconds: int | None = None) -> bool:
        if self.redis is None:
            return False
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            await self.redis.set(key, serialized, ex=ttl)
            return True
        except Exception:
            return False