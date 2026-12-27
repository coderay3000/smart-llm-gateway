import time
import uuid

from fastapi import FastAPI, Request
from app.config import get_settings
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceMessage,
    GatewayMeta,
    UsageInfo,
)

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="OpenAI-compatible LLM Gateway with tiered routing, caching, and fallback.",
)


@app.middleware("http")
async def add_request_id_header(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = request_id

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health/live", tags=["Health"])
async def health_live():
    return {"status": "alive", "service": settings.app_name}


@app.get("/health/ready", tags=["Health"])
async def health_ready():
    return {
        "status": "ready",
        "env": settings.app_env,
        "groq_configured": bool(settings.groq_api_key),
        "gemini_configured": bool(settings.gemini_api_key),
    }


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse, tags=["Gateway"])
async def chat_completions(payload: ChatCompletionRequest, request: Request):
    start_time = time.perf_counter()
    request_id = request.state.request_id
    last_user_text = payload.messages[-1].content

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model="mock-echo",
        choices=[
            ChatCompletionChoice(
                message=ChoiceMessage(
                    content=f"[ECHO - Phase 1 dummy] Tumne bheja: {last_user_text}"
                )
            )
        ],
        usage=UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        gateway_meta=GatewayMeta(
            request_id=request_id,
            route="chat",
            route_layer="stub",
            provider="mock",
            latency_ms=latency_ms,
        ),
    )