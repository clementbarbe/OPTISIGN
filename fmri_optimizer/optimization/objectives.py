"""Objective functions for design optimisation."""

from __future__ import annotations

from typing import Dict, Optional

from fmri_optimizer.core.types import DesignCandidate


def weighted_efficiency(
    candidate: DesignCandidate,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Scalar fitness: weighted sum of detection + estimation efficiency.

    Returns
    -------
    float
        Combined efficiency (higher is better).  Returns 0 if metrics
        are not yet computed.
    """
    w = weights or {"detection": 0.5, "estimation": 0.5}
    m = candidate.metrics
    return (
        w.get("detection", 0.5) * m.efficiency_detection
        + w.get("estimation", 0.5) * m.efficiency_estimation
    )


def penalized_efficiency(
    candidate: DesignCandidate,
    weights: Optional[Dict[str, float]] = None,
    max_corr_threshold: float = 0.4,
    max_vif_threshold: float = 5.0,
) -> float:
    """Efficiency with penalty for high collinearity.

    Applies a multiplicative penalty when max |r| or max VIF
    exceeds the given thresholds.
    """
    base = weighted_efficiency(candidate, weights)
    m = candidate.metrics
    penalty = 1.0

    if m.max_abs_correlation > max_corr_threshold:
        excess = m.max_abs_correlation - max_corr_threshold
        penalty *= max(0.0, 1.0 - excess * 2)

    if m.max_vif > max_vif_threshold:
        excess = m.max_vif - max_vif_threshold
        penalty *= max(0.0, 1.0 - excess * 0.1)

    return base * penalty