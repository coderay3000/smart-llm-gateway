import asyncio
import httpx
import pytest

from app.circuit_breaker import CircuitBreaker, CircuitState
from app.providers import (
    AllProvidersFailedError,
    OpenAICompatibleProvider,
    ProviderAPIError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    calculate_backoff_delay,
    call_with_resilience,
)
from tests.conftest import StubProvider, make_provider_result


def _make_provider(name: str = "groq") -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name=name,
        base_url="https://example.test/v1",
        api_key="sk-fake",
        model="fake-model",
        timeout_seconds=5.0,
    )


@pytest.mark.asyncio
async def test_provider_success_and_total_tokens_fallback():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "fake-model-v1",
                "choices": [
                    {"message": {"content": "Hi!"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await _make_provider().chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            client=client,
        )

    assert result.content == "Hi!"
    assert result.provider == "groq"
    assert result.total_tokens == 18


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_exc", "expected_retryable"),
    [
        (429, ProviderRateLimitError, True),
        (401, ProviderAuthError, False),
        (503, ProviderAPIError, True),
        (400, ProviderAPIError, False),
    ],
)
async def test_provider_http_error_mapping(status_code, expected_exc, expected_retryable):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text="error body")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(expected_exc) as exc_info:
            await _make_provider().chat_completion(
                messages=[{"role": "user", "content": "hi"}],
                client=client,
            )
    assert exc_info.value.retryable is expected_retryable


@pytest.mark.asyncio
async def test_provider_timeout_and_invalid_json():
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        with pytest.raises(ProviderTimeoutError):
            await _make_provider().chat_completion(
                messages=[{"role": "user", "content": "hi"}],
                client=client,
            )

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json{{{")

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json_handler)) as client:
        with pytest.raises(ProviderAPIError):
            await _make_provider().chat_completion(
                messages=[{"role": "user", "content": "hi"}],
                client=client,
            )


@pytest.mark.asyncio
async def test_resilience_retries_then_succeeds(monkeypatch):
    async def instant_sleep(_delay: float):
        return None

    monkeypatch.setattr(asyncio, "sleep", instant_sleep)

    groq = StubProvider(
        "groq",
        "m1",
        [
            ProviderRateLimitError("429", provider="groq", status_code=429, retryable=True),
            make_provider_result("Recovered!", provider="groq", model="m1"),
        ],
    )
    breakers = {"groq": CircuitBreaker("groq", failure_threshold=2)}
    res = await call_with_resilience(
        provider_order=["groq"],
        providers={"groq": groq},
        breakers=breakers,
        messages=[{"role": "user", "content": "hi"}],
        max_retries=2,
        backoff_base_seconds=0.01,
    )
    assert res.result.content == "Recovered!"
    assert res.fallback_used is False
    assert res.attempts == 2
    assert len(groq.calls) == 2


@pytest.mark.asyncio
async def test_resilience_auth_error_skips_retry_and_falls_back():
    gemini = StubProvider(
        "gemini",
        "g1",
        [ProviderAuthError("401", provider="gemini", status_code=401, retryable=False)],
    )
    groq = StubProvider(
        "groq",
        "q1",
        [make_provider_result("Backup reply", provider="groq", model="q1")],
    )
    breakers = {
        "gemini": CircuitBreaker("gemini", failure_threshold=1),
        "groq": CircuitBreaker("groq", failure_threshold=1),
    }

    res = await call_with_resilience(
        provider_order=["gemini", "groq"],
        providers={"gemini": gemini, "groq": groq},
        breakers=breakers,
        messages=[{"role": "user", "content": "code"}],
        max_retries=2,
    )
    assert len(gemini.calls) == 1  # No retry on non-retryable 401
    assert res.fallback_used is True
    assert res.fallback_reason == "auth_error"
    assert res.result.provider == "groq"
    assert breakers["gemini"].state == CircuitState.CLOSED
    assert res.fallback_events == [("gemini", "groq", "auth_error")]


@pytest.mark.asyncio
async def test_resilience_all_fail_raises():
    gemini = StubProvider(
        "gemini",
        "g1",
        [ProviderRateLimitError("429", provider="gemini", status_code=429, retryable=True)],
    )
    groq = StubProvider(
        "groq",
        "q1",
        [ProviderTimeoutError("timeout", provider="groq", retryable=True)],
    )
    breakers = {
        "gemini": CircuitBreaker("gemini", failure_threshold=1),
        "groq": CircuitBreaker("groq", failure_threshold=1),
    }

    with pytest.raises(AllProvidersFailedError) as exc_info:
        await call_with_resilience(
            provider_order=["gemini", "groq"],
            providers={"gemini": gemini, "groq": groq},
            breakers=breakers,
            messages=[{"role": "user", "content": "hi"}],
            max_retries=0,
        )
    assert len(exc_info.value.errors) == 2
    assert breakers["gemini"].state == CircuitState.OPEN
    assert breakers["groq"].state == CircuitState.OPEN


def test_backoff_delay_is_bounded():
    delay = calculate_backoff_delay(attempt=10, base_delay=0.5, max_delay=4.0)
    assert 4.0 <= delay <= 4.25