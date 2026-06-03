"""
Fundamental data-types shared across the entire package.

Every module speaks through these types — they are the single source of truth
for what a *design candidate* looks like once generated.
"""

from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional, Sequence

import numpy as np


# ── Atomic events ────────────────────────────────────────────────────

@dc.dataclass(frozen=True, slots=True)
class Event:
    """A single stimulus event in the design timeline."""

    onset: float
    """Event onset in seconds from scan start."""

    condition_index: int
    """Zero-based index into ``Protocol.conditions``."""

    duration: float
    """Event duration in seconds (0 for impulse)."""

    parametric_value: float = 1.0
    """Parametric modulator amplitude (1.0 = unmodulated)."""


@dc.dataclass(frozen=True, slots=True)
class NullEvent:
    """An explicit null / rest period inserted into the design."""

    onset: float
    duration: float


# ── Design metrics ───────────────────────────────────────────────────

@dc.dataclass
class DesignMetrics:
    """Container for all quality metrics of a single design candidate."""

    efficiency_detection: float = 0.0
    efficiency_estimation: float = 0.0
    efficiency_combined: float = 0.0

    individual_variance: Optional[np.ndarray] = None
    individual_efficiency: Optional[np.ndarray] = None

    pairwise_variance: Optional[Dict[str, float]] = None
    pairwise_efficiency: Optional[Dict[str, float]] = None

    contrast_efficiency: Optional[Dict[str, float]] = None

    correlation_matrix: Optional[np.ndarray] = None
    max_abs_correlation: float = 0.0
    mean_abs_correlation: float = 0.0

    vif: Optional[Dict[str, float]] = None
    max_vif: float = 0.0
    condition_number: float = 0.0

    isi_mean: float = 0.0
    isi_std: float = 0.0
    isi_min: float = 0.0
    isi_max: float = 0.0
    isi_array: Optional[np.ndarray] = None

    balance_chi2: float = 0.0
    n_consecutive_repeats: int = 0

    mde_individual: float = 0.0
    mde_differential: float = 0.0

    power_individual: float = 0.0
    power_differential: float = 0.0


# ── Full design candidate ───────────────────────────────────────────

@dc.dataclass
class DesignCandidate:
    """A complete design candidate ready for evaluation or export."""

    events: List[Event]
    null_events: List[NullEvent] = dc.field(default_factory=list)
    metrics: DesignMetrics = dc.field(default_factory=DesignMetrics)

    design_matrix: Optional[np.ndarray] = None
    """Full design matrix (n_volumes × n_regressors)."""

    condition_matrix: Optional[np.ndarray] = None
    """Condition-only sub-matrix (n_volumes × n_conditions)."""

    high_res_matrix: Optional[np.ndarray] = None
    """High-resolution pre-downsampling matrix."""

    column_names: List[str] = dc.field(default_factory=list)

    seed: Optional[int] = None
    """RNG seed used to generate this candidate (for reproducibility)."""

    # ── helpers ───────────────────────────────────────────────────
    @property
    def n_events(self) -> int:
        return len(self.events)

    @property
    def sorted_events(self) -> List[Event]:
        return sorted(self.events, key=lambda e: e.onset)

    def onsets_array(self) -> np.ndarray:
        return np.array([e.onset for e in self.sorted_events])

    def conditions_array(self) -> np.ndarray:
        return np.array([e.condition_index for e in self.sorted_events])

    def isi_array(self) -> np.ndarray:
        """Onset-to-onset inter-stimulus intervals."""
        onsets = self.onsets_array()
        return np.diff(onsets) if len(onsets) > 1 else np.array([])

    def true_isi_array(self, durations: Sequence[float]) -> np.ndarray:
        """Offset-to-onset gaps (accounting for event duration)."""
        ev = self.sorted_events
        gaps = []
        for i in range(len(ev) - 1):
            gap = ev[i + 1].onset - ev[i].onset - durations[ev[i].condition_index]
            gaps.append(gap)
        return np.array(gaps) if gaps else np.array([])