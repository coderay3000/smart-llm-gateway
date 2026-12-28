import asyncio
from dataclasses import dataclass, field
import random
import time
import httpx

from app.circuit_breaker import CircuitBreaker, CircuitState


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class ProviderRateLimitError(ProviderError):
    """429 Too Many Requests — retry ya backup provider par switch karo."""


class ProviderTimeoutError(ProviderError):
    """Provider time par jawab nahi de paya — retry/fallback karo."""


class ProviderAuthError(ProviderError):
    """401/403 — API key galat ya permission missing hai. Retry mat karo."""


class ProviderAPIError(ProviderError):
    """Baaki HTTP errors (500, 400, 404, network error, bad JSON)."""


class AllProvidersFailedError(Exception):
    def __init__(self, message: str, errors: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or []


@dataclass
class ProviderResult:
    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str
    latency_ms: float


@dataclass
class ResilienceResult:
    result: ProviderResult
    fallback_used: bool = False
    fallback_reason: str | None = None
    attempts: int = 1
    fallback_events: list[tuple[str, str, str]] = field(default_factory=list)


def _error_reason(exc: ProviderError) -> str:
    if isinstance(exc, ProviderRateLimitError):
        return "rate_limit"
    if isinstance(exc, ProviderTimeoutError):
        return "timeout"
    if isinstance(exc, ProviderAuthError):
        return "auth_error"
    if exc.status_code is not None and exc.status_code >= 500:
        return "server_error"
    return "provider_error"


def calculate_backoff_delay(
    attempt: int,
    base_delay: float = 0.4,
    max_delay: float = 4.0,
) -> float:
    exp_delay = min(max_delay, base_delay * (2**attempt))
    jitter = random.uniform(0.0, base_delay * 0.5)
    return exp_delay + jitter


class OpenAICompatibleProvider:
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 15.0,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.model)

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> ProviderResult:
        if not self.is_configured:
            raise ProviderAuthError(
                message=f"{self.name} is missing API key or model ID",
                provider=self.name,
                retryable=False,
            )

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        start_time = time.perf_counter()

        try:
            if client is not None:
                response = await client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as temp_client:
                    response = await temp_client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                message=f"{self.name} timed out after {self.timeout_seconds}s",
                provider=self.name,
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderAPIError(
                message=f"{self.name} network error: {exc}",
                provider=self.name,
                retryable=True,
            ) from exc

        status = response.status_code
        if status == 429:
            raise ProviderRateLimitError(
                message=f"{self.name} hit rate limit (429)",
                provider=self.name,
                status_code=429,
                retryable=True,
            )
        if status in (401, 403):
            raise ProviderAuthError(
                message=f"{self.name} auth failed ({status}): {response.text[:300]}",
                provider=self.name,
                status_code=status,
                retryable=False,
            )
        if status >= 500:
            raise ProviderAPIError(
                message=f"{self.name} server error ({status}): {response.text[:300]}",
                provider=self.name,
                status_code=status,
                retryable=True,
            )
        if status >= 400:
            raise ProviderAPIError(
                message=f"{self.name} client error ({status}): {response.text[:300]}",
                provider=self.name,
                status_code=status,
                retryable=False,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderAPIError(
                message=f"{self.name} returned invalid JSON",
                provider=self.name,
                status_code=status,
                retryable=True,
            ) from exc

        choices = data.get("choices") or []
        if not choices:
            raise ProviderAPIError(
                message=f"{self.name} returned empty choices",
                provider=self.name,
                status_code=status,
                retryable=True,
            )

        first_choice = choices[0]
        message = first_choice.get("message") or {}
        content = message.get("content") or ""
        finish_reason = first_choice.get("finish_reason") or "stop"

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(
            usage.get("total_tokens") or (prompt_tokens + completion_tokens)
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return ProviderResult(
            content=content,
            model=data.get("model") or self.model,
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
        )


async def call_with_resilience(
    provider_order: list[str],
    providers: dict[str, OpenAICompatibleProvider],
    breakers: dict[str, CircuitBreaker],
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int | None = None,
    max_retries: int = 2,
    backoff_base_seconds: float = 0.4,
    client: httpx.AsyncClient | None = None,
) -> ResilienceResult:
    errors: list[str] = []
    fallback_events: list[tuple[str, str, str]] = []
    total_attempts = 0
    last_failed_provider: str | None = None
    last_failure_reason: str | None = None

    for provider_name in provider_order:
        provider = providers.get(provider_name)
        if provider is None or not provider.is_configured:
            errors.append(f"{provider_name}: not configured")
            last_failed_provider = provider_name
            last_failure_reason = "not_configured"
            continue

        breaker = breakers[provider_name]
        if not breaker.allow_request():
            errors.append(f"{provider_name}: circuit open")
            last_failed_provider = provider_name
            last_failure_reason = "circuit_open"
            continue

        is_probe = breaker.state == CircuitState.HALF_OPEN
        probe_resolved = False
        retries = 0 if is_probe else max(0, max_retries)
        provider_failed = False

        try:
            for attempt in range(retries + 1):
                total_attempts += 1
                try:
                    result = await provider.chat_completion(
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        client=client,
                    )
                    breaker.record_success()
                    probe_resolved = True

                    fallback_used = last_failed_provider is not None
                    if fallback_used and last_failed_provider and last_failure_reason:
                        fallback_events.append(
                            (last_failed_provider, provider_name, last_failure_reason)
                        )
                    return ResilienceResult(
                        result=result,
                        fallback_used=fallback_used,
                        fallback_reason=last_failure_reason if fallback_used else None,
                        attempts=total_attempts,
                        fallback_events=fallback_events,
                    )
                except ProviderError as exc:
                    reason = _error_reason(exc)
                    errors.append(f"{provider_name} (try {attempt + 1}): {exc}")

                    if exc.retryable and attempt < retries:
                        delay = calculate_backoff_delay(attempt, backoff_base_seconds)
                        await asyncio.sleep(delay)
                        continue

                    if exc.retryable:
                        breaker.record_failure()
                        probe_resolved = True
                    elif is_probe:
                        breaker.release_probe()
                        probe_resolved = True

                    last_failed_provider = provider_name
                    last_failure_reason = reason
                    provider_failed = True
                    break
        finally:
            if is_probe and not probe_resolved:
                breaker.release_probe()

        if not provider_failed:
            break

    raise AllProvidersFailedError(
        message="All configured LLM providers failed to respond.",
        errors=errors,
    )