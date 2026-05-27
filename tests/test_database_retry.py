"""Tests for database retry logic."""

import httpx
import pytest

from kozzle_tts.database import DatabaseError, _retry_on_network_error


class _CallTracker:
    """Helper to track call counts and simulate failures."""

    def __init__(self, fail_count: int, exc: Exception):
        self.calls = 0
        self.fail_count = fail_count
        self.exc = exc

    def __call__(self):
        self.calls += 1
        if self.calls <= self.fail_count:
            raise self.exc
        return "ok"


def test_retry_succeeds_first_try():
    """No retries needed when first call succeeds."""

    @_retry_on_network_error
    def succeed():
        return "ok"

    assert succeed() == "ok"


def test_retry_succeeds_after_transport_error():
    """Recovers after transient transport errors."""
    tracker = _CallTracker(fail_count=2, exc=httpx.ConnectError("connection refused"))

    @_retry_on_network_error
    def flaky():
        return tracker()

    assert flaky() == "ok"
    assert tracker.calls == 3


def test_retry_succeeds_after_http_status_error():
    """Recovers after transient HTTP 500 errors."""
    request = httpx.Request("GET", "https://example.com")
    response = httpx.Response(500, request=request)
    tracker = _CallTracker(
        fail_count=1,
        exc=httpx.HTTPStatusError("server error", request=request, response=response),
    )

    @_retry_on_network_error
    def flaky():
        return tracker()

    assert flaky() == "ok"
    assert tracker.calls == 2


def test_retry_exhausted_raises_database_error():
    """Raises DatabaseError after all retries fail."""
    tracker = _CallTracker(fail_count=10, exc=httpx.ConnectTimeout("timeout"))

    @_retry_on_network_error
    def always_fail():
        return tracker()

    with pytest.raises(DatabaseError, match="Failed after 3 retries"):
        always_fail()
    assert tracker.calls == 3


def test_retry_non_network_error_propagates():
    """Non-network exceptions are not retried."""

    @_retry_on_network_error
    def bad_code():
        raise ValueError("not a network error")

    with pytest.raises(ValueError, match="not a network error"):
        bad_code()


def test_retry_preserves_function_metadata():
    """Decorator preserves wrapped function name and docstring."""

    @_retry_on_network_error
    def my_func():
        """My docstring."""
        return True

    assert my_func.__name__ == "my_func"
    assert my_func.__doc__ == "My docstring."
