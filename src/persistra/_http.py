"""Bounded, rate-controlled requests shared by the two provider clients."""

import math
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import requests

from persistra.errors import (
    AuthenticationError,
    EntitlementError,
    NoDataError,
    ProviderError,
    RateLimitError,
    RequestError,
    ResponseError,
)

_TRANSIENT = {408, 429, 500, 502, 503, 504}


class HttpClient:
    """Make sequential requests within one caller-assigned rate allowance."""

    def __init__(
        self,
        provider: str,
        base_url: str,
        api_key: str,
        key_parameter: str,
        *,
        requests_per_minute: float,
        timeout: float,
        retries: int,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise AuthenticationError(f"{provider}: provide a nonempty API key")
        for name, value in [("timeout", timeout), ("requests_per_minute", requests_per_minute)]:
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.key_parameter = key_parameter
        self.timeout = timeout
        self.retries = retries
        self._spacing = 60.0 / requests_per_minute
        self._next_request = 0.0
        self._session = requests.Session()
        self._closed = False

    def close(self) -> None:
        self._session.close()
        self._closed = True

    def get(self, path: str, params: dict[str, str | int]) -> tuple[dict[str, Any], datetime]:
        if self._closed:
            raise RuntimeError("The provider client is closed")
        url = self.base_url + ("/" + path.lstrip("/") if path else "")
        for attempt in range(self.retries + 1):
            wait = self._next_request - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._next_request = time.monotonic() + self._spacing
            try:
                response = self._session.get(
                    url,
                    params={**params, self.key_parameter: self.api_key},
                    timeout=self.timeout,
                    allow_redirects=False,
                )
            except (
                requests.Timeout,
                requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            ) as error:
                if attempt < self.retries:
                    time.sleep(2.0**attempt)
                    continue
                raise RequestError(
                    f"{self.provider}: {type(error).__name__} after retries"
                ) from None
            except requests.RequestException:
                raise RequestError(f"{self.provider}: request failed") from None

            retrieved_at = datetime.now(UTC)
            try:
                payload = response.json()
            except ValueError:
                payload = None
            failure = self._failure(payload, response.status_code)
            retryable = response.status_code in _TRANSIENT or isinstance(failure, RateLimitError)
            if retryable and attempt < self.retries:
                delay = _retry_after(response.headers.get("Retry-After"), retrieved_at)
                response.close()
                if delay is not None and delay > 60:
                    raise failure or RequestError(
                        f"{self.provider}: Retry-After exceeds 60 seconds"
                    )
                time.sleep(delay if delay is not None else 2.0**attempt)
                continue
            response.close()
            if failure is not None:
                raise failure
            if not response.content:
                raise NoDataError(f"{self.provider}: empty response body")
            if payload is None:
                raise ResponseError(f"{self.provider}: expected a JSON object")
            if not isinstance(payload, dict):
                raise ResponseError(f"{self.provider}: expected a JSON object")
            if not payload:
                raise NoDataError(f"{self.provider}: empty response")
            return payload, retrieved_at
        raise AssertionError("Request attempts were not executed")

    def _failure(self, payload: Any, status: int) -> ProviderError | None:
        message = ""
        if isinstance(payload, dict):
            for field in ("error_message", "Error Message", "Note", "Information"):
                if field in payload:
                    message = str(payload[field])
                    break
            if not message and "message" in payload and payload["message"] != "success":
                message = str(payload["message"])
        message = message.replace(self.api_key, "[redacted]")
        lower = message.lower()
        description = (
            f"{self.provider}: {message[:500]}" if message else f"{self.provider}: HTTP {status}"
        )
        if status == 401:
            return AuthenticationError(description)
        if status == 429 or any(
            term in lower
            for term in (
                "rate limit",
                "call frequency",
                "requests per",
                "calls per",
                "too many requests",
            )
        ):
            return RateLimitError(description)
        if any(term in lower for term in ("api key", "apikey", "api_key")) and any(
            term in lower
            for term in ("invalid", "missing", "bad ", "not registered", "not a 32", "not valid")
        ):
            return AuthenticationError(description)
        if status == 403 or any(
            term in lower for term in ("premium", "entitlement", "subscription")
        ):
            return EntitlementError(description)
        if status >= 300:
            return RequestError(description)
        if message:
            return ResponseError(description)
        return None


def _retry_after(value: str | None, now: datetime) -> float | None:
    if value is None:
        return None
    if value.strip().isascii() and value.strip().isdigit():
        return float(value.strip())
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            return None
        return max(0.0, (when - now).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None
