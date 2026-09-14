"""Failures that callers can distinguish when acquiring provider data."""


class ProviderError(RuntimeError):
    """A provider could not satisfy the request."""


class AuthenticationError(ProviderError):
    """The API key is missing or rejected."""


class EntitlementError(ProviderError):
    """The account cannot access the requested data."""


class RateLimitError(ProviderError):
    """The provider's request allowance prevented acquisition."""


class NoDataError(ProviderError):
    """The response contains no observations, rather than missing-valued rows."""


class ResponseError(ProviderError):
    """The response cannot be interpreted using the endpoint's fields."""


class RequestError(ProviderError):
    """An HTTP or network failure prevented acquisition."""
