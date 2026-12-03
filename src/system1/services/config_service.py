"""Configuration service."""
from __future__ import annotations

from system1.core.settings import load_settings, redacted_config


class ConfigService:
    def show(self) -> dict:
        settings = load_settings()
        return redacted_config(settings)

    def validate(self) -> dict:
        settings = load_settings()
        return {
            "status": "valid",
            "environment": settings.application.environment,
            "trading_mode": settings.trading.mode,
        }


__all__ = ["ConfigService"]