from dataclasses import dataclass
import time
import httpx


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

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        if not self.api_key or not self.model:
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
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, headers=headers, json=payload)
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