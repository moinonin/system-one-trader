"""Exchange exception mapping (Spec §6.4)."""
from __future__ import annotations

from system1.core.exceptions import ExchangeError


class ExchangeConnectionError(ExchangeError):
    pass


class ExchangeAuthenticationError(ExchangeError):
    pass


class ExchangeRateLimitError(ExchangeError):
    pass


class ExchangeUnsupportedOperation(ExchangeError):
    """The exchange/CCXT cannot perform the requested operation.

    Never silently simulate an unsupported operation (Spec §6.4).
    """


class OrderRejectedError(ExchangeError):
    pass


def map_ccxt_error(exc: Exception) -> ExchangeError:
    name = type(exc).__name__.lower()
    message = str(exc)
    if "authentication" in name or "permission" in name:
        return ExchangeAuthenticationError(message)
    if "ratelimit" in name or "ddos" in name:
        return ExchangeRateLimitError(message)
    if "network" in name or "requesttimeout" in name or "exchangeNotAvailable" in name:
        return ExchangeConnectionError(message)
    if "notsupported" in name or "invalid" in name and "method" in message.lower():
        return ExchangeUnsupportedOperation(message)
    if "insufficient" in name or "order" in name and "reject" in message.lower():
        return OrderRejectedError(message)
    return ExchangeError(message)
