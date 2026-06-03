"""ISI and jitter generation utilities."""

from __future__ import annotations

from typing import List

import numpy as np

from fmri_optimizer.core.constraints import DesignConstraints


def generate_isis(
    n_gaps: int,
    constraints: DesignConstraints,
) -> np.ndarray:
    """Sample inter-stimulus intervals from the specified distribution.

    Parameters
    ----------
    n_gaps : int
        Number of ISI values to generate.
    constraints : DesignConstraints
        Constraints specifying distribution type and bounds.

    Returns
    -------
    np.ndarray
        Array of ISI values in seconds.
    """
    dist = constraints.isi_distribution
    lo = constraints.min_isi
    hi = constraints.max_isi
    mu = max(constraints.isi_mean, lo)

    if dist == "fixed":
        isis = np.full(n_gaps, mu)

    elif dist == "uniform":
        isis = np.random.uniform(lo, hi, n_gaps)

    elif dist == "exponential":
        # Shifted exponential: ISI = lo + Exp(mu - lo)
        rate = mu - lo
        if rate <= 0:
            isis = np.full(n_gaps, lo)
        else:
            isis = lo + np.random.exponential(rate, n_gaps)
        isis = np.clip(isis, lo, hi)

    elif dist == "geometric":
        p = 1.0 / max(mu, 1.0)
        isis = lo + np.random.geometric(p, n_gaps).astype(float)
        isis = np.clip(isis, lo, hi)

    else:
        raise ValueError(f"Unknown ISI distribution: {dist}")

    # Add jitter on top
    if constraints.jitter_max > constraints.jitter_min:
        jitter = np.random.uniform(
            constraints.jitter_min, constraints.jitter_max, n_gaps
        )
        isis += jitter

    return isis


def distribute_null_time(
    total_null: float,
    n_gaps: int,
    ter: float,
    constraints: DesignConstraints,
) -> np.ndarray:
    """Distribute available null time across gaps using Dirichlet-like sampling.

    This approach (used by OPTseq) ensures all null time is used
    while producing varied ISIs.

    Parameters
    ----------
    total_null : float
        Total available null/rest time in seconds.
    n_gaps : int
        Number of inter-event gaps (typically n_events + 1).
    ter : float
        Temporal resolution for rounding.
    constraints : DesignConstraints
        ISI bounds.

    Returns
    -------
    np.ndarray
        Gap durations summing to *total_null*.
    """
    if total_null <= 0 or n_gaps <= 0:
        return np.zeros(max(n_gaps, 0))

    raw = np.random.exponential(1.0, n_gaps)
    gaps = (raw / raw.sum()) * total_null

    # Round to temporal resolution
    gaps = np.round(gaps / ter) * ter
    gaps = np.maximum(gaps, 0)

    # Correct rounding error
    gaps[0] += total_null - gaps.sum()
    gaps = np.maximum(gaps, 0)

    return gaps