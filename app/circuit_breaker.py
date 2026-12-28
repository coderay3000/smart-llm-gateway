from enum import Enum
import time


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Per-provider circuit breaker: CLOSED -> OPEN -> HALF_OPEN."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds

        self.state: CircuitState = CircuitState.CLOSED
        self.failure_count: int = 0
        self.opened_at: float | None = None
        self._half_open_in_flight: bool = False

    def allow_request(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True

        if self.state == CircuitState.OPEN:
            if (
                self.opened_at is None
                or (time.monotonic() - self.opened_at) >= self.recovery_timeout_seconds
            ):
                self.state = CircuitState.HALF_OPEN
                self._half_open_in_flight = True
                return True
            return False

        # HALF_OPEN: allow only a single probe request at a time
        if not self._half_open_in_flight:
            self._half_open_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self.failure_count = 0
        self.opened_at = None
        self._half_open_in_flight = False
        self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self.failure_count += 1
        self._half_open_in_flight = False
        if (
            self.state == CircuitState.HALF_OPEN
            or self.failure_count >= self.failure_threshold
        ):
            self.state = CircuitState.OPEN
            self.opened_at = time.monotonic()

    def release_probe(self) -> None:
        if self.state == CircuitState.HALF_OPEN:
            self._half_open_in_flight = False

    def state_code(self) -> int:
        return {
            CircuitState.CLOSED: 0,
            CircuitState.HALF_OPEN: 1,
            CircuitState.OPEN: 2,
        }[self.state]

    def snapshot(self) -> dict:
        return {
            "provider": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
        }