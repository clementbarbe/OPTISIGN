"""Input validation helpers."""

from __future__ import annotations

from typing import Any


def validate_positive(value: float, name: str) -> float:
    """Raise ``ValueError`` if *value* is not strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")
    return value


def validate_range(
    value: float, lo: float, hi: float, name: str
) -> float:
    """Raise ``ValueError`` if *value* is outside [lo, hi]."""
    if value < lo or value > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}.")
    return value


def validate_non_empty(lst: list, name: str) -> list:
    """Raise ``ValueError`` if *lst* is empty."""
    if not lst:
        raise ValueError(f"{name} must not be empty.")
    return lst