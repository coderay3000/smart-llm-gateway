from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REQUESTS_TOTAL = Counter(
    "gateway_requests_total",
    "Total LLM gateway requests",
    ["route", "provider", "status", "cache_hit"],
)

FALLBACKS_TOTAL = Counter(
    "gateway_fallbacks_total",
    "Total provider fallback events",
    ["from_provider", "to_provider", "reason"],
)

REQUEST_LATENCY_MS = Histogram(
    "gateway_request_latency_ms",
    "Request latency in milliseconds",
    ["route", "provider", "cache_hit"],
    buckets=(5, 20, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000),
)

TOKENS_TOTAL = Counter(
    "gateway_tokens_total",
    "Total tokens processed by provider",
    ["provider", "token_type"],
)

ESTIMATED_COST_USD_TOTAL = Counter(
    "gateway_estimated_cost_usd_total",
    "Estimated shadow cost in USD",
    ["provider"],
)

ESTIMATED_SAVED_USD_TOTAL = Counter(
    "gateway_estimated_saved_usd_total",
    "Estimated shadow cost saved in USD compared to flagship baseline",
)

RATE_LIMITED_TOTAL = Counter(
    "gateway_rate_limited_total",
    "Total requests rejected with 429 by gateway rate limiter",
    ["client_id"],
)

CIRCUIT_BREAKER_STATE = Gauge(
    "gateway_circuit_breaker_state",
    "Circuit breaker state (0=closed, 1=half_open, 2=open)",
    ["provider"],
)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST