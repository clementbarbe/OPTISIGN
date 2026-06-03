"""Configuration management."""

from fmri_optimizer.config.defaults import DEFAULT_CONFIG
from fmri_optimizer.config.presets import PRESETS, get_preset

__all__ = ["DEFAULT_CONFIG", "PRESETS", "get_preset"]