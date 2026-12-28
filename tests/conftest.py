from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.providers import ProviderResult


class FakeRedis:
    """In-memory Redis fake supporting get/set/ping and sliding-window Lua eval."""

    def __init__(self):
        self.store: dict[str, str | bytes] = {}
        self.zsets: dict[str, list[tuple[str, int]]] = {}
        self.fail_on_ops = False

    async def aclose(self) -> None:
        return None

    async def ping(self) -> bool:
        if self.fail_on_ops:
            raise ConnectionError("Redis offline")
        return True

    async def get(self, key: str):
        if self.fail_on_ops:
            raise ConnectionError("Redis offline")
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        if self.fail_on_ops:
            raise ConnectionError("Redis offline")
        self.store[key] = value
        return True

    async def eval(
        self,
        _script: str,
        _numkeys: int,
        key: str,
        now_ms: int,
        window_ms: int,
        limit: int,
        member: str,
    ):
        if self.fail_on_ops:
            raise ConnectionError("Redis offline")
        window_start = now_ms - window_ms
        entries = [
            (m, score)
            for (m, score) in self.zsets.get(key, [])
            if score > window_start
        ]
        if len(entries) >= limit:
            entries.sort(key=lambda pair: pair[1])
            oldest_score = entries[0][1]
            retry_after_ms = max(0, window_ms - (now_ms - oldest_score))
            self.zsets[key] = entries
            return [0, 0, retry_after_ms]

        entries.append((member, now_ms))
        self.zsets[key] = entries
        remaining = limit - len(entries)
        return [1, remaining, 0]


class FakeDB:
    """In-memory DatabaseManager fake for E2E API tests."""

    def __init__(self):
        self.rows: list[dict] = []

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def log_request(self, data: dict) -> None:
        self.rows.append(dict(data))

    async def get_recent_logs(self, limit: int = 50) -> list[dict]:
        return list(reversed(self.rows))[:limit]

    async def get_stats_summary(self) -> dict:
        total = len(self.rows)
        hits = sum(1 for r in self.rows if r.get("cache_hit"))
        fallbacks = sum(1 for r in self.rows if r.get("fallback_used"))
        return {
            "db_connected": True,
            "total_requests": total,
            "cache_hits": hits,
            "cache_hit_rate_pct": round((hits / total) * 100, 2) if total else 0.0,
            "fallbacks": fallbacks,
            "rate_limited": sum(1 for r in self.rows if r.get("status") == "rate_limited"),
            "errors": sum(1 for r in self.rows if r.get("status") == "error"),
            "total_prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in self.rows),
            "total_completion_tokens": sum(int(r.get("completion_tokens", 0)) for r in self.rows),
            "total_tokens": sum(int(r.get("total_tokens", 0)) for r in self.rows),
            "avg_latency_ms": 1.0 if total else 0.0,
            "total_estimated_cost_usd": sum(float(r.get("estimated_cost_usd", 0.0)) for r in self.rows),
            "total_estimated_saved_usd": sum(float(r.get("estimated_saved_usd", 0.0)) for r in self.rows),
            "estimated_savings_pct": 0.0,
            "by_route": {},
            "by_provider": {},
        }


class StubProvider:
    """Controllable async provider stub returning queued results or raising errors."""

    def __init__(self, name: str, model: str, outcomes: list):
        self.name = name
        self.model = model
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        client=None,
    ) -> ProviderResult:
        self.calls.append(
            {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        )
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_provider_result(
    content: str = "Hello from stub",
    provider: str = "groq",
    model: str = "stub-model",
    prompt_tokens: int = 20,
    completion_tokens: int = 10,
) -> ProviderResult:
    return ProviderResult(
        content=content,
        model=model,
        provider=provider,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        finish_reason="stop",
        latency_ms=12.5,
    )