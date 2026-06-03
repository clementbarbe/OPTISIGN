"""Scanner / paradigm presets for quick setup."""

from __future__ import annotations

from typing import Dict, Any

PRESETS: Dict[str, Dict[str, Any]] = {
    "3T_standard": {
        "label": "3 T — Standard BOLD",
        "scanner": {"field_strength": 3.0, "tr": 2.0, "n_volumes": 300,
                     "oversampling": 0.1},
        "hrf_model": "canonical",
        "typical_sigma": 1.5,
        "typical_effect": 1.0,
    },
    "3T_fast": {
        "label": "3 T — Multi-band fast TR",
        "scanner": {"field_strength": 3.0, "tr": 0.8, "n_volumes": 750,
                     "oversampling": 0.1},
        "hrf_model": "canonical",
        "typical_sigma": 2.0,
        "typical_effect": 0.8,
    },
    "7T_bold": {
        "label": "7 T — BOLD",
        "scanner": {"field_strength": 7.0, "tr": 2.0, "n_volumes": 480,
                     "oversampling": 0.1},
        "hrf_model": "7T_BOLD",
        "typical_sigma": 2.0,
        "typical_effect": 0.8,
    },
    "7T_vaso": {
        "label": "7 T — VASO (CBV)",
        "scanner": {"field_strength": 7.0, "tr": 3.0, "n_volumes": 200,
                     "oversampling": 0.1},
        "hrf_model": "7T_VASO",
        "typical_sigma": 3.0,
        "typical_effect": 1.2,
    },
}


def get_preset(name: str) -> Dict[str, Any]:
    """Retrieve a named preset, raising ``KeyError`` if unknown."""
    if name not in PRESETS:
        available = ", ".join(PRESETS)
        raise KeyError(f"Unknown preset '{name}'. Available: {available}")
    return PRESETS[name]