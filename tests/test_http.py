"""Exercise provider failures, bounded retries, and local request spacing offline."""

import json
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import pytest
import requests

from persistra import _http
from persistra._http import HttpClient
from persistra.errors import (
    AuthenticationError,
    EntitlementError,
    NoDataError,
    RateLimitError,
    RequestError,
    ResponseError,
)

_KEY = "private-provider-credential"


@dataclass
class Clock:
    current: float = 0.0
    sleeps: list[float] = field(default_factory=list)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.current += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(_http.time, "monotonic", lambda: clock.current)
    monkeypatch.setattr(_http.time, "sleep", clock.sleep)
    return clock


def response(
    payload: Any,
    status: int = 200,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode()
    result._content_consumed = True
    result.headers.update(headers or {})
    return result


@pytest.fixture
def serve(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[list[requests.Response | requests.RequestException]], list[dict[str, Any]]]:
    def install(
        outcomes: list[requests.Response | requests.RequestException],
    ) -> list[dict[str, Any]]:
        pending = iter(outcomes)
        calls: list[dict[str, Any]] = []

        def get(session: requests.Session, url: str, **kwargs: Any) -> requests.Response:
            calls.append({"url": url, **kwargs})
            outcome = next(pending)
            if isinstance(outcome, requests.RequestException):
                raise outcome
            return outcome

        monkeypatch.setattr(requests.Session, "get", get)
        return calls

    return install


def client(*, retries: int = 2, requests_per_minute: float = 150) -> HttpClient:
    return HttpClient(
        "Alpha Vantage",
        "https://provider.example/query/",
        _KEY,
        "apikey",
        requests_per_minute=requests_per_minute,
        timeout=7,
        retries=retries,
    )


def test_transient_http_retries_preserve_request_and_timeout(serve, clock: Clock) -> None:
    calls = serve([response({}, 503), response({}, 502), response({"data": [1]})])
    params: dict[str, str | int] = {"function": "TIME_SERIES_DAILY", "symbol": "IBM"}
    payload, retrieved_at = client().get("", params)

    assert payload == {"data": [1]}
    assert retrieved_at.tzinfo == UTC
    assert (
        calls
        == [
            {
                "url": "https://provider.example/query",
                "params": {**params, "apikey": _KEY},
                "timeout": 7,
                "allow_redirects": False,
            }
        ]
        * 3
    )
    assert "apikey" not in params
    assert clock.sleeps == [1.0, 2.0]


def test_truncated_response_can_be_retried(serve) -> None:
    calls = serve([requests.exceptions.ChunkedEncodingError("truncated"), response({"data": [1]})])
    payload, _ = client().get("", {})
    assert payload == {"data": [1]}
    assert len(calls) == 2


def test_empty_response_body_is_distinct_from_invalid_json(serve) -> None:
    empty = response(None)
    empty._content = b""
    serve([empty])
    with pytest.raises(NoDataError, match="empty response body"):
        client().get("", {})


def test_rate_limit_message_mentioning_api_key_is_not_authentication_failure(serve) -> None:
    serve([response({"error_message": "Rate limit for api_key exceeded"}, 429)])
    with pytest.raises(RateLimitError):
        client(retries=0).get("", {})


def test_invalid_apikey_parameter_is_an_authentication_failure(serve) -> None:
    calls = serve([response({"Error Message": "The parameter apikey is invalid or missing."})])
    with pytest.raises(AuthenticationError):
        client().get("", {})
    assert len(calls) == 1


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_transient_http_failure_exhausts_bounded_retries(serve, status: int) -> None:
    calls = serve([response({}, status) for _ in range(3)])
    expected = RateLimitError if status == 429 else RequestError
    with pytest.raises(expected, match=f"HTTP {status}"):
        client().get("", {})
    assert len(calls) == 3


def test_retry_after_seconds_controls_delay(serve, clock: Clock) -> None:
    calls = serve([response({}, 429, {"Retry-After": " 4 "}), response({"data": [1]})])
    client().get("", {})
    assert len(calls) == 2
    assert clock.sleeps == [4.0]


def test_retry_after_http_date_controls_delay(
    serve, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 9, 12, 12, tzinfo=UTC)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(_http, "datetime", FrozenDateTime)
    header = format_datetime(now + timedelta(seconds=5), usegmt=True)
    serve([response({}, 429, {"Retry-After": header}), response({"data": [1]})])
    client().get("", {})
    assert clock.sleeps == [5.0]


def test_excessive_retry_after_stops_without_waiting(serve, clock: Clock) -> None:
    calls = serve([response({}, 429, {"Retry-After": "61"})])
    with pytest.raises(RateLimitError):
        client().get("", {})
    assert len(calls) == 1
    assert clock.sleeps == []


def test_responses_are_closed_before_retry_and_return(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = [response({}, 503), response({"data": [1]})]
    closed: list[requests.Response] = []
    monkeypatch.setattr(requests.Response, "close", lambda result: closed.append(result))
    serve(responses)
    client().get("", {})
    assert closed == responses


def test_invalid_retry_after_uses_backoff(serve, clock: Clock) -> None:
    serve([response({}, 503, {"Retry-After": "not-a-date"}), response({"data": [1]})])
    client().get("", {})
    assert clock.sleeps == [1.0]


def test_request_spacing_applies_across_calls_and_retries(serve, clock: Clock) -> None:
    serve([response({"data": [1]}), response({}, 503), response({"data": [2]})])
    provider = client(requests_per_minute=20)
    provider.get("", {})
    provider.get("", {})
    assert clock.sleeps == [3.0, 1.0, 2.0]
    assert clock.current == 6.0


@pytest.mark.parametrize("failure", [requests.Timeout, requests.ConnectionError])
def test_network_exhaustion_hides_credentials(serve, failure, clock: Clock) -> None:
    calls = serve([failure(f"failed at https://provider.example/?apikey={_KEY}")] * 3)
    with pytest.raises(RequestError, match=failure.__name__) as caught:
        client().get("", {})
    rendered = "".join(traceback.format_exception(caught.value))
    assert _KEY not in rendered
    assert len(calls) == 3
    assert clock.sleeps == [1.0, 2.0]


def test_nontransient_network_error_is_not_retried(serve) -> None:
    calls = serve([requests.RequestException(f"request failed: {_KEY}")])
    with pytest.raises(RequestError) as caught:
        client().get("", {})
    assert _KEY not in "".join(traceback.format_exception(caught.value))
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("payload", "status", "expected"),
    [
        ({"Error Message": f"Invalid API key {_KEY}"}, 200, AuthenticationError),
        ({"Information": "This is a premium endpoint"}, 200, EntitlementError),
        ({"error_code": 400, "error_message": f"Bad api_key: {_KEY}"}, 400, AuthenticationError),
        ({}, 401, AuthenticationError),
        ({}, 403, EntitlementError),
        ({}, 404, RequestError),
        ({}, 302, RequestError),
    ],
)
def test_permanent_provider_errors_do_not_retry(serve, payload, status, expected) -> None:
    calls = serve([response(payload, status)])
    with pytest.raises(expected) as caught:
        client().get("", {})
    assert _KEY not in "".join(traceback.format_exception(caught.value))
    assert len(calls) == 1


def test_rate_limit_envelope_is_retried_even_with_http_success(serve, clock: Clock) -> None:
    calls = serve(
        [response({"Note": "Your API call frequency exceeds the limit"}), response({"data": [1]})]
    )
    client().get("", {})
    assert len(calls) == 2
    assert clock.sleeps == [1.0]


def test_empty_object_is_distinct_from_malformed_json(serve) -> None:
    malformed = response(None)
    malformed._content = b"<html>upstream proxy failure</html>"
    serve([response({}), malformed])
    provider = client()
    with pytest.raises(NoDataError, match="empty response"):
        provider.get("", {})
    with pytest.raises(ResponseError, match="JSON object"):
        provider.get("", {})


@pytest.mark.parametrize("payload", [None, [], "unexpected"])
def test_json_success_requires_an_object(serve, payload) -> None:
    serve([response(payload)])
    with pytest.raises(ResponseError, match="JSON object"):
        client().get("", {})


def test_success_message_preserves_payload(serve) -> None:
    payload = {"message": "success", "data": [{"symbol": "IBM"}]}
    serve([response(payload)])
    assert client().get("", {})[0] == payload


def test_artificial_sample_message_is_rejected(serve) -> None:
    calls = serve([response({"message": "This is an artificial sample for demonstration"})])
    with pytest.raises(ResponseError, match="artificial sample"):
        client().get("", {})
    assert len(calls) == 1


def test_close_releases_session_and_prevents_requests(
    serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = serve([])
    closed: list[requests.Session] = []
    monkeypatch.setattr(requests.Session, "close", lambda session: closed.append(session))
    provider = client()
    provider.close()
    assert len(closed) == 1
    with pytest.raises(RuntimeError, match="closed"):
        provider.get("", {})
    assert calls == []
