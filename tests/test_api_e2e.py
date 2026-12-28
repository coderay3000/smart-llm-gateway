from fastapi.testclient import TestClient
import pytest

from app.auth import parse_api_keys
from app.cache import RedisCache
from app.circuit_breaker import CircuitBreaker
from app.config import Settings
import app.main as main_module
from app.providers import ProviderRateLimitError
from app.rate_limit import SlidingWindowRateLimiter
from app.router import TieredRouter
from tests.conftest import FakeDB, FakeRedis, StubProvider, make_provider_result


@pytest.fixture()
def client_ctx(monkeypatch, tmp_path):
    def _no_redis(*_args, **_kwargs):
        raise ConnectionError("skip real redis in unit tests")

    async def _no_db(self):
        return False

    monkeypatch.setattr(main_module.aioredis, "from_url", _no_redis)
    monkeypatch.setattr(main_module.DatabaseManager, "connect", _no_db)

    fake_redis = FakeRedis()
    fake_db = FakeDB()
    groq = StubProvider(
        "groq",
        "groq-fast",
        [make_provider_result("Groq reply", provider="groq", model="groq-fast")],
    )
    gemini = StubProvider(
        "gemini",
        "gem-strong",
        [make_provider_result("Gemini reply", provider="gemini", model="gem-strong")],
    )

    test_settings = Settings(
        app_name="SmartLLM Gateway",
        app_env="test",
        auth_enabled=True,
        gateway_api_keys="tester:sk-test-123",
        max_retries=0,
        retry_backoff_base_seconds=0.0,
        rate_limit_requests=3,
        rate_limit_window_seconds=60,
    )

    with TestClient(main_module.app) as client:
        app = client.app
        app.state.settings = test_settings
        app.state.hashed_api_keys = parse_api_keys(test_settings.gateway_api_keys)
        app.state.redis = fake_redis
        app.state.cache = RedisCache(fake_redis, ttl_seconds=60)
        app.state.rate_limiter = SlidingWindowRateLimiter(
            fake_redis,
            limit=test_settings.rate_limit_requests,
            window_seconds=test_settings.rate_limit_window_seconds,
        )
        app.state.db = fake_db
        app.state.router = TieredRouter(model_path=tmp_path / "none.joblib")
        app.state.providers = {"groq": groq, "gemini": gemini}
        app.state.breakers = {
            "groq": CircuitBreaker("groq", failure_threshold=2),
            "gemini": CircuitBreaker("gemini", failure_threshold=2),
        }
        yield client, groq, gemini, fake_db


def test_health_endpoints_and_request_id(client_ctx):
    client, *_ = client_ctx
    live = client.get("/health/live", headers={"X-Request-ID": "req_custom123"})
    assert live.status_code == 200
    assert live.headers["X-Request-ID"] == "req_custom123"

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["redis_connected"] is True
    assert body["postgres_connected"] is True


def test_auth_rejects_missing_and_invalid_keys(client_ctx):
    client, *_ = client_ctx
    payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}

    assert client.post("/v1/chat/completions", json=payload).status_code == 401
    assert (
        client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer wrong-key"},
        ).status_code
        == 401
    )


def test_chat_completion_cache_hit_and_analytics(client_ctx):
    client, groq, _gemini, fake_db = client_ctx
    headers = {"Authorization": "Bearer sk-test-123"}
    payload = {"model": "auto", "messages": [{"role": "user", "content": "hello there"}]}

    r1 = client.post("/v1/chat/completions", json=payload, headers=headers)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["gateway_meta"]["route"] == "chat"
    assert d1["gateway_meta"]["provider"] == "groq"
    assert d1["gateway_meta"]["cache_hit"] is False
    assert len(groq.calls) == 1

    r2 = client.post("/v1/chat/completions", json=payload, headers=headers)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["gateway_meta"]["cache_hit"] is True
    assert d2["gateway_meta"]["estimated_cost_usd"] == 0.0
    assert len(groq.calls) == 1  # Served from cache, no extra upstream call

    api_hdr = {"X-API-Key": "sk-test-123"}
    assert client.get("/v1/models", headers=api_hdr).status_code == 200
    logs = client.get("/v1/logs", headers=api_hdr).json()
    stats = client.get("/v1/stats", headers=api_hdr).json()
    assert logs["count"] == 2
    assert stats["cache_hits"] == 1
    assert len(fake_db.rows) == 2


def test_code_route_falls_back_on_primary_429(client_ctx):
    client, groq, gemini, _fake_db = client_ctx
    gemini.outcomes = [
        ProviderRateLimitError("429", provider="gemini", status_code=429, retryable=True)
    ]

    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-test-123"},
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "debug my sql query"}],
        },
    )
    assert resp.status_code == 200
    meta = resp.json()["gateway_meta"]
    assert meta["route"] == "code"
    assert meta["provider"] == "groq"
    assert meta["fallback_used"] is True
    assert len(gemini.calls) == 1
    assert len(groq.calls) == 1


def test_rate_limit_and_validation_and_metrics(client_ctx):
    client, *_ = client_ctx
    headers = {"Authorization": "Bearer sk-test-123"}

    bad = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "auto", "messages": [{"role": "user", "content": "   "}]},
    )
    assert bad.status_code == 422

    for i in range(3):
        ok = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "auto", "messages": [{"role": "user", "content": f"ping {i}"}]},
        )
        assert ok.status_code == 200

    blocked = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "auto", "messages": [{"role": "user", "content": "ping overflow"}]},
    )
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers
    assert blocked.headers["X-RateLimit-Remaining"] == "0"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "gateway_requests_total" in metrics_resp.text