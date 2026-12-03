"""Platform exception hierarchy."""
from __future__ import annotations


class System1Error(Exception):
    """Base class for every platform error."""


class ConfigurationError(System1Error):
    """Invalid or missing configuration."""


class ExchangeError(System1Error):
    """Exchange connectivity or exchange-side failure."""


class DataError(System1Error):
    """Market-data download, storage, or validation failure."""


class ModelError(System1Error):
    """System 1 model loading, inference, or contract failure."""


class RiskError(System1Error):
    """Risk-engine rejection or limit violation."""


class ExecutionError(System1Error):
    """Order submission, cancellation, or fill failure."""


class PersistenceError(System1Error):
    """Database or repository failure."""
