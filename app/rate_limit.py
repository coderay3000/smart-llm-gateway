from dataclasses import dataclass
import time
import uuid

SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

local window_start = now_ms - window_ms
redis.call('ZREMRANGEBYSCORE', key, 0, window_start)

local current_count = redis.call('ZCARD', key)
if current_count >= limit then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_after_ms = window_ms
    if oldest[2] then
        retry_after_ms = math.max(0, window_ms - (now_ms - tonumber(oldest[2])))
    end
    return {0, 0, retry_after_ms}
end

redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
local remaining = limit - current_count - 1
return {1, remaining, 0}
"""


@dataclass
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int
    degraded: bool = False


class SlidingWindowRateLimiter:
    def __init__(self, redis_client, limit: int = 30, window_seconds: int = 60):
        self.redis = redis_client
        self.limit = limit
        self.window_seconds = window_seconds

    async def check(self, client_id: str) -> RateLimitResult:
        if self.redis is None:
            return RateLimitResult(
                allowed=True,
                limit=self.limit,
                remaining=self.limit,
                retry_after_seconds=0,
                degraded=True,
            )

        key = f"gw:ratelimit:{client_id}"
        now_ms = int(time.time() * 1000)
        window_ms = self.window_seconds * 1000
        member = f"{now_ms}-{uuid.uuid4().hex[:8]}"

        try:
            res = await self.redis.eval(
                SLIDING_WINDOW_LUA,
                1,
                key,
                now_ms,
                window_ms,
                self.limit,
                member,
            )
            allowed = bool(int(res[0]))
            remaining = int(res[1])
            retry_ms = int(res[2])
            retry_after_s = max(1, (retry_ms + 999) // 1000) if not allowed else 0
            return RateLimitResult(
                allowed=allowed,
                limit=self.limit,
                remaining=remaining,
                retry_after_seconds=retry_after_s,
                degraded=False,
            )
        except Exception:
            # Fail-open policy: rate-limiter outage should not block live traffic
            return RateLimitResult(
                allowed=True,
                limit=self.limit,
                remaining=self.limit,
                retry_after_seconds=0,
                degraded=True,
            )