import app.circuit_breaker as cb_module
from app.circuit_breaker import CircuitBreaker, CircuitState


def test_starts_closed_and_opens_on_threshold():
    cb = CircuitBreaker("groq", failure_threshold=3, recovery_timeout_seconds=30.0)
    assert cb.state == CircuitState.CLOSED
    assert cb.state_code() == 0
    assert cb.allow_request() is True

    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.CLOSED

    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.state_code() == 2
    assert cb.allow_request() is False


def test_half_open_single_probe_and_recovery(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(cb_module.time, "monotonic", lambda: clock["now"])

    cb = CircuitBreaker("gemini", failure_threshold=1, recovery_timeout_seconds=10.0)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    # Advance past recovery timeout -> exactly one probe allowed
    clock["now"] = 111.0
    assert cb.allow_request() is True
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.state_code() == 1
    assert cb.allow_request() is False

    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 0
    assert cb.allow_request() is True


def test_half_open_failure_reopens_and_release_probe_frees_slot(monkeypatch):
    clock = {"now": 50.0}
    monkeypatch.setattr(cb_module.time, "monotonic", lambda: clock["now"])

    cb = CircuitBreaker("groq", failure_threshold=1, recovery_timeout_seconds=5.0)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    clock["now"] = 56.0
    assert cb.allow_request() is True
    assert cb.allow_request() is False

    # Non-retryable error releases probe slot without closing
    cb.release_probe()
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True

    # Probe failure immediately re-opens circuit
    cb.record_failure()
    assert cb.state == CircuitState.OPEN