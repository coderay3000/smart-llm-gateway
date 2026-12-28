import pytest

from app.cache import RedisCache, build_cache_key
from app.pricing import calculate_shadow_cost
from app.rate_limit import SlidingWindowRateLimiter
from tests.conftest import FakeRedis


def test_cache_key_determinism():
    k1 = build_cache_key({"a": 1, "b": 2})
    k2 = build_cache_key({"b": 2, "a": 1})
    k3 = build_cache_key({"a": 1, "b": 3})
    assert k1 == k2
    assert k1 != k3
    assert k1.startswith("gw:cache:v1:")


@pytest.mark.asyncio
async def test_redis_cache_roundtrip_and_fail_open():
    fake = FakeRedis()
    cache = RedisCache(fake, ttl_seconds=60)

    assert await cache.get("missing") is None
    assert await cache.set("k1", {"content": "hello", "total_tokens": 5}) is True
    assert await cache.get("k1") == {"content": "hello", "total_tokens": 5}

    # Simulate bytes value from non-decoded Redis client
    fake.store["k2"] = b'{"content":"bytes"}'
    assert await cache.get("k2") == {"content": "bytes"}

    # Redis outage degrades gracefully
    fake.fail_on_ops = True
    assert await cache.get("k1") is None
    assert await cache.set("k3", {"x": 1}) is False


@pytest.mark.asyncio
async def test_rate_limiter_enforces_limit_and_fails_open():
    fake = FakeRedis()
    limiter = SlidingWindowRateLimiter(fake, limit=2, window_seconds=60)

    r1 = await limiter.check("dev")
    r2 = await limiter.check("dev")
    r3 = await limiter.check("dev")

    assert r1.allowed is True and r1.remaining == 1
    assert r2.allowed is True and r2.remaining == 0
    assert r3.allowed is False and r3.remaining == 0 and r3.retry_after_seconds >= 1

    # Different client has independent bucket
    other = await limiter.check("devpilot")
    assert other.allowed is True

    # Fail-open when Redis throws
    fake.fail_on_ops = True
    degraded = await limiter.check("dev")
    assert degraded.allowed is True and degraded.degraded is True


def test_shadow_pricing_cache_savings():
    actual, saved = calculate_shadow_cost("cache", 100, 200, cache_hit=True)
    assert actual == 0.0
    assert saved == pytest.approx(0.00225)