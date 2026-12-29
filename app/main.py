from contextlib import asynccontextmanager
from pathlib import Path
import time
import uuid

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import httpx
import redis.asyncio as aioredis

from app.auth import AuthenticatedClient, parse_api_keys, require_api_key
from app.cache import RedisCache, build_cache_key
from app.circuit_breaker import CircuitBreaker
from app.config import get_settings
from app.db import DatabaseManager
from app.logging_config import configure_logging
from app.metrics import (
    CIRCUIT_BREAKER_STATE,
    ESTIMATED_COST_USD_TOTAL,
    ESTIMATED_SAVED_USD_TOTAL,
    FALLBACKS_TOTAL,
    RATE_LIMITED_TOTAL,
    REQUEST_LATENCY_MS,
    REQUESTS_TOTAL,
    TOKENS_TOTAL,
    render_metrics,
)
from app.pricing import calculate_shadow_cost
from app.providers import (
    AllProvidersFailedError,
    OpenAICompatibleProvider,
    call_with_resilience,
)
from app.rate_limit import SlidingWindowRateLimiter
from app.router import TieredRouter, provider_order_for_route
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceMessage,
    GatewayMeta,
    UsageInfo,
)

settings = get_settings()
logger = configure_logging(settings.log_level)


def _sync_breaker_metrics(breakers: dict[str, CircuitBreaker]) -> None:
    for name, breaker in breakers.items():
        CIRCUIT_BREAKER_STATE.labels(provider=name).set(breaker.state_code())


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = settings
    app.state.hashed_api_keys = parse_api_keys(settings.gateway_api_keys)
    app.state.http_client = httpx.AsyncClient()

    # Redis setup (graceful fail-open if unavailable)
    redis_client = None
    try:
        candidate = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        await candidate.ping()
        redis_client = candidate
    except Exception as exc:
        logger.warning(
            "redis_unavailable",
            extra={"event_data": {"error": str(exc), "redis_url": settings.redis_url}},
        )

    app.state.redis = redis_client
    app.state.cache = RedisCache(redis_client, ttl_seconds=settings.cache_ttl_seconds)
    app.state.rate_limiter = SlidingWindowRateLimiter(
        redis_client,
        limit=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )

    # PostgreSQL setup (graceful degrade if unavailable)
    db = DatabaseManager(settings.database_url)
    db_ok = await db.connect()
    if not db_ok:
        logger.warning(
            "postgres_unavailable",
            extra={"event_data": {"database_configured": True}},
        )
    app.state.db = db

    # Router, providers & circuit breakers
    app.state.router = TieredRouter(
        model_path=Path(settings.ml_model_path),
        ml_confidence_threshold=settings.ml_confidence_threshold,
    )
    app.state.providers = {
        "groq": OpenAICompatibleProvider(
            name="groq",
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            timeout_seconds=settings.request_timeout_seconds,
        ),
        "gemini": OpenAICompatibleProvider(
            name="gemini",
            base_url=settings.gemini_base_url,
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout_seconds=settings.request_timeout_seconds,
        ),
    }
    app.state.breakers = {
        name: CircuitBreaker(
            name=name,
            failure_threshold=settings.cb_failure_threshold,
            recovery_timeout_seconds=settings.cb_recovery_timeout_seconds,
        )
        for name in app.state.providers
    }
    _sync_breaker_metrics(app.state.breakers)

    logger.info(
        "gateway_started",
        extra={
            "event_data": {
                "env": settings.app_env,
                "redis_connected": redis_client is not None,
                "postgres_connected": db_ok,
                "auth_enabled": settings.auth_enabled,
                "api_clients_loaded": len(app.state.hashed_api_keys),
            }
        },
    )

    yield

    await app.state.http_client.aclose()
    if app.state.redis is not None:
        await app.state.redis.aclose()
    await app.state.db.close()


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=(
        "Production-grade OpenAI-compatible LLM Gateway with tiered routing, "
        "Redis caching, rate limiting, circuit breakers, shadow pricing, and observability."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8001",
        "http://localhost:8001",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"
if DASHBOARD_DIR.exists():
    app.mount("/dashboard", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="dashboard")


@app.get("/", include_in_schema=False)
async def root_redirect():
    return RedirectResponse(url="/dashboard/")


@app.middleware("http")
async def add_request_id_header(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health/live", tags=["Health"])
async def health_live(request: Request):
    return {"status": "alive", "service": request.app.state.settings.app_name}


@app.get("/health/ready", tags=["Health"])
async def health_ready(request: Request):
    redis_ok = False
    if request.app.state.redis is not None:
        try:
            redis_ok = bool(await request.app.state.redis.ping())
        except Exception:
            redis_ok = False

    db_ok = await request.app.state.db.ping()
    providers_info = {
        name: provider.is_configured
        for name, provider in request.app.state.providers.items()
    }
    any_provider = any(providers_info.values())
    is_ready = redis_ok and db_ok and any_provider

    content = {
        "status": "ready" if is_ready else "degraded",
        "env": request.app.state.settings.app_env,
        "redis_connected": redis_ok,
        "postgres_connected": db_ok,
        "providers_configured": providers_info,
        "circuit_breakers": {
            name: cb.snapshot() for name, cb in request.app.state.breakers.items()
        },
    }
    return JSONResponse(status_code=200 if is_ready else 503, content=content)


@app.get("/metrics", tags=["Observability"])
async def metrics():
    data, content_type = render_metrics()
    return Response(content=data, media_type=content_type)


@app.get("/v1/models", tags=["Gateway"])
async def list_models(
    request: Request,
    _client: AuthenticatedClient = Depends(require_api_key),
):
    providers: dict[str, OpenAICompatibleProvider] = request.app.state.providers
    now_ts = int(time.time())
    models = [{"id": "auto", "object": "model", "created": now_ts, "owned_by": "gateway"}]
    for name, provider in providers.items():
        if provider.is_configured:
            models.append(
                {
                    "id": name,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": name,
                    "upstream_model": provider.model,
                }
            )
    return {"object": "list", "data": models}


@app.get("/v1/logs", tags=["Analytics"])
async def get_logs(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    _client: AuthenticatedClient = Depends(require_api_key),
):
    logs = await request.app.state.db.get_recent_logs(limit=limit)
    return {"count": len(logs), "logs": logs}


@app.get("/v1/stats", tags=["Analytics"])
async def get_stats(
    request: Request,
    _client: AuthenticatedClient = Depends(require_api_key),
):
    stats = await request.app.state.db.get_stats_summary()
    stats["circuit_breakers"] = {
        name: cb.snapshot() for name, cb in request.app.state.breakers.items()
    }
    return stats


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["Gateway"],
)
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
    client: AuthenticatedClient = Depends(require_api_key),
):
    start_time = time.perf_counter()
    request_id = request.state.request_id
    last_user_text = payload.messages[-1].content
    prompt_preview = last_user_text[:200]
    gw_settings = request.app.state.settings

    # 1. Sliding-window rate limit check
    rl = await request.app.state.rate_limiter.check(client.client_id)
    response.headers["X-RateLimit-Limit"] = str(rl.limit)
    response.headers["X-RateLimit-Remaining"] = str(rl.remaining)
    if not rl.allowed:
        RATE_LIMITED_TOTAL.labels(client_id=client.client_id).inc()
        REQUESTS_TOTAL.labels(
            route="unknown", provider="none", status="rate_limited", cache_hit="false"
        ).inc()
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        await request.app.state.db.log_request(
            {
                "request_id": request_id,
                "client_id": client.client_id,
                "prompt_preview": prompt_preview,
                "route": "chat",
                "route_layer": "rate_limit",
                "route_confidence": 1.0,
                "provider": "none",
                "model": "",
                "status": "rate_limited",
                "status_code": 429,
                "cache_hit": False,
                "fallback_used": False,
                "latency_ms": latency_ms,
                "error_message": "Client rate limit exceeded",
            }
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={
                "Retry-After": str(rl.retry_after_seconds),
                "X-RateLimit-Limit": str(rl.limit),
                "X-RateLimit-Remaining": "0",
            },
        )

    # 2. Tiered intent routing
    decision = request.app.state.router.route(last_user_text)

    # 3. Redis exact prompt cache lookup
    cache_payload = {
        "model": payload.model.strip().lower(),
        "messages": [m.model_dump() for m in payload.messages],
        "temperature": payload.temperature,
        "max_tokens": payload.max_tokens,
    }
    cache_key = build_cache_key(cache_payload)
    cached = await request.app.state.cache.get(cache_key)
    if cached is not None:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        prompt_tok = int(cached.get("prompt_tokens", 0))
        comp_tok = int(cached.get("completion_tokens", 0))
        total_tok = int(cached.get("total_tokens", prompt_tok + comp_tok))
        est_cost, est_saved = calculate_shadow_cost(
            provider="cache",
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            cache_hit=True,
        )

        REQUESTS_TOTAL.labels(
            route=decision.route,
            provider=cached.get("provider", "cache"),
            status="success",
            cache_hit="true",
        ).inc()
        REQUEST_LATENCY_MS.labels(
            route=decision.route,
            provider="cache",
            cache_hit="true",
        ).observe(latency_ms)
        if est_saved > 0:
            ESTIMATED_SAVED_USD_TOTAL.inc(est_saved)

        await request.app.state.db.log_request(
            {
                "request_id": request_id,
                "client_id": client.client_id,
                "prompt_preview": prompt_preview,
                "route": decision.route,
                "route_layer": decision.layer,
                "route_confidence": decision.confidence,
                "provider": cached.get("provider", "cache"),
                "model": cached.get("model", ""),
                "status": "success",
                "status_code": 200,
                "cache_hit": True,
                "fallback_used": False,
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": total_tok,
                "latency_ms": latency_ms,
                "estimated_cost_usd": est_cost,
                "estimated_saved_usd": est_saved,
            }
        )
        logger.info(
            "request_completed",
            extra={
                "event_data": {
                    "request_id": request_id,
                    "client_id": client.client_id,
                    "route": decision.route,
                    "route_layer": decision.layer,
                    "provider": cached.get("provider", "cache"),
                    "cache_hit": True,
                    "fallback_used": False,
                    "latency_ms": latency_ms,
                    "estimated_saved_usd": est_saved,
                }
            },
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=cached.get("model", "cached"),
            choices=[
                ChatCompletionChoice(
                    message=ChoiceMessage(content=cached.get("content", "")),
                    finish_reason=cached.get("finish_reason", "stop"),
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                total_tokens=total_tok,
            ),
            gateway_meta=GatewayMeta(
                request_id=request_id,
                route=decision.route,
                route_layer=decision.layer,
                provider=cached.get("provider", "cache"),
                cache_hit=True,
                fallback_used=False,
                latency_ms=latency_ms,
                estimated_cost_usd=est_cost,
                estimated_saved_usd=est_saved,
            ),
        )

    # 4. Determine provider order (explicit override or smart route)
    providers: dict[str, OpenAICompatibleProvider] = request.app.state.providers
    requested_model = payload.model.strip().lower()
    if requested_model in providers:
        others = [name for name in ("gemini", "groq") if name != requested_model]
        provider_order = [requested_model, *others]
    else:
        provider_order = provider_order_for_route(decision.route)

    messages_dicts = [m.model_dump() for m in payload.messages]

    # 5. Call upstream providers with retry, backoff+jitter, circuit breaker & fallback
    try:
        resilience = await call_with_resilience(
            provider_order=provider_order,
            providers=providers,
            breakers=request.app.state.breakers,
            messages=messages_dicts,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            max_retries=gw_settings.max_retries,
            backoff_base_seconds=gw_settings.retry_backoff_base_seconds,
            client=request.app.state.http_client,
        )
    except AllProvidersFailedError as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        REQUESTS_TOTAL.labels(
            route=decision.route,
            provider="none",
            status="error",
            cache_hit="false",
        ).inc()
        await request.app.state.db.log_request(
            {
                "request_id": request_id,
                "client_id": client.client_id,
                "prompt_preview": prompt_preview,
                "route": decision.route,
                "route_layer": decision.layer,
                "route_confidence": decision.confidence,
                "provider": "none",
                "model": "",
                "status": "error",
                "status_code": 503,
                "cache_hit": False,
                "fallback_used": True,
                "fallback_reason": "all_providers_failed",
                "latency_ms": latency_ms,
                "error_message": "; ".join(exc.errors)[:1000],
            }
        )
        logger.error(
            "all_providers_failed",
            extra={
                "event_data": {
                    "request_id": request_id,
                    "route": decision.route,
                    "errors": exc.errors,
                    "latency_ms": latency_ms,
                }
            },
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"message": str(exc), "errors": exc.errors},
        ) from exc
    finally:
        _sync_breaker_metrics(request.app.state.breakers)

    res = resilience.result
    total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    est_cost, est_saved = calculate_shadow_cost(
        provider=res.provider,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        cache_hit=False,
    )

    # 6. Cache fresh response
    await request.app.state.cache.set(
        cache_key,
        {
            "content": res.content,
            "model": res.model,
            "provider": res.provider,
            "finish_reason": res.finish_reason,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
        },
    )

    # 7. Metrics, audit log & structured JSON log
    REQUESTS_TOTAL.labels(
        route=decision.route,
        provider=res.provider,
        status="success",
        cache_hit="false",
    ).inc()
    REQUEST_LATENCY_MS.labels(
        route=decision.route,
        provider=res.provider,
        cache_hit="false",
    ).observe(total_latency_ms)
    TOKENS_TOTAL.labels(provider=res.provider, token_type="prompt").inc(
        res.prompt_tokens
    )
    TOKENS_TOTAL.labels(provider=res.provider, token_type="completion").inc(
        res.completion_tokens
    )
    if est_cost > 0:
        ESTIMATED_COST_USD_TOTAL.labels(provider=res.provider).inc(est_cost)
    if est_saved > 0:
        ESTIMATED_SAVED_USD_TOTAL.inc(est_saved)
    for from_p, to_p, reason in resilience.fallback_events:
        FALLBACKS_TOTAL.labels(
            from_provider=from_p, to_provider=to_p, reason=reason
        ).inc()

    await request.app.state.db.log_request(
        {
            "request_id": request_id,
            "client_id": client.client_id,
            "prompt_preview": prompt_preview,
            "route": decision.route,
            "route_layer": decision.layer,
            "route_confidence": decision.confidence,
            "provider": res.provider,
            "model": res.model,
            "status": "success",
            "status_code": 200,
            "cache_hit": False,
            "fallback_used": resilience.fallback_used,
            "fallback_reason": resilience.fallback_reason,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.total_tokens,
            "latency_ms": total_latency_ms,
            "estimated_cost_usd": est_cost,
            "estimated_saved_usd": est_saved,
        }
    )

    logger.info(
        "request_completed",
        extra={
            "event_data": {
                "request_id": request_id,
                "client_id": client.client_id,
                "route": decision.route,
                "route_layer": decision.layer,
                "provider": res.provider,
                "model": res.model,
                "cache_hit": False,
                "fallback_used": resilience.fallback_used,
                "fallback_reason": resilience.fallback_reason,
                "attempts": resilience.attempts,
                "total_tokens": res.total_tokens,
                "latency_ms": total_latency_ms,
                "estimated_cost_usd": est_cost,
                "estimated_saved_usd": est_saved,
            }
        },
    )

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=res.model,
        choices=[
            ChatCompletionChoice(
                message=ChoiceMessage(content=res.content),
                finish_reason=res.finish_reason,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            total_tokens=res.total_tokens,
        ),
        gateway_meta=GatewayMeta(
            request_id=request_id,
            route=decision.route,
            route_layer=decision.layer,
            provider=res.provider,
            cache_hit=False,
            fallback_used=resilience.fallback_used,
            latency_ms=total_latency_ms,
            estimated_cost_usd=est_cost,
            estimated_saved_usd=est_saved,
        ),
    )