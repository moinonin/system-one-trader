"""Dependency-injection container for shared application services."""
from __future__ import annotations

from dataclasses import dataclass

from system1.core.settings import Settings, load_settings


@dataclass
class ServiceContainer:
    settings: Settings

    @classmethod
    def build(cls, profile: str | None = None) -> "ServiceContainer":
        return cls(settings=load_settings(profile))
