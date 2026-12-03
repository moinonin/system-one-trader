"""Feature vector validation (Spec §4.4)."""
from __future__ import annotations

import math
from typing import Iterable


class FeatureValidationError(ValueError):
    pass


def validate_feature_vector(
    values: Iterable[float], names: list[str], *, strict: bool = True
) -> None:
    values = list(values)
    if len(values) != len(names):
        raise FeatureValidationError(
            f"feature length mismatch: {len(values)} values for {len(names)} names"
        )
    for name, value in zip(names, values):
        if value is None:
            raise FeatureValidationError(f"missing feature {name!r}")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise FeatureValidationError(f"non-numeric feature {name!r}: {value!r}") from exc
        if not math.isfinite(number):
            raise FeatureValidationError(f"non-finite feature {name!r}: {number!r}")
        if strict and abs(number) > 1e9:
            raise FeatureValidationError(f"out-of-range feature {name!r}: {number!r}")


def validate_mapping(mapping: dict[str, float], required: list[str]) -> None:
    missing = [name for name in required if name not in mapping]
    if missing:
        raise FeatureValidationError(f"missing required features: {', '.join(missing)}")
    validate_feature_vector([mapping[name] for name in required], required)
