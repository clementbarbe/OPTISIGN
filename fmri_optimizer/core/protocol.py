"""Protocol and condition definitions."""

from __future__ import annotations

import dataclasses as dc
from typing import Dict, List, Optional

from fmri_optimizer.core.scanner import ScannerParams
from fmri_optimizer.core.constraints import DesignConstraints, EventCountMode
from fmri_optimizer.core.contrasts import Contrast


@dc.dataclass
class ParametricModulator:
    """A parametric regressor attached to a condition."""
    name: str
    values: Optional[List[float]] = None
    distribution: str = "fixed"       # "fixed", "uniform", "normal"
    params: Dict[str, float] = dc.field(default_factory=dict)


@dc.dataclass
class Condition:
    """A single experimental condition.

    Parameters
    ----------
    name : str
        Short machine-readable label (e.g. ``"D1"``).
    label : str
        Human-readable description (e.g. ``"Index finger"``).
    duration : float
        Event duration in seconds.
    frequency : float
        Relative frequency weight (normalised internally).
    color : str
        Hex colour for visualisation.
    modulators : list[ParametricModulator]
        Optional parametric modulators.
    """

    name: str = "Cond"
    label: str = ""
    duration: float = 1.0
    frequency: float = 1.0
    color: str = "#377eb8"
    modulators: List[ParametricModulator] = dc.field(default_factory=list)


@dc.dataclass
class Protocol:
    """Complete experimental protocol specification.

    This is the top-level object handed to generators and optimisers.
    """

    name: str = "Untitled"
    scanner: ScannerParams = dc.field(default_factory=ScannerParams)
    conditions: List[Condition] = dc.field(default_factory=list)
    contrasts: List[Contrast] = dc.field(default_factory=list)
    constraints: DesignConstraints = dc.field(default_factory=DesignConstraints)
    hrf_model: str = "canonical"
    design_type: str = "event_related"   # event_related | block | mixed
    null_fraction: float = 0.0           # fraction of null events
    polyfit_order: int = 2               # polynomial drift order
    hrf_include_deriv_temp: bool = False
    hrf_include_deriv_disp: bool = False

    # ── derived ──────────────────────────────────────────────────
    @property
    def n_conditions(self) -> int:
        return len(self.conditions)

    @property
    def total_duration(self) -> float:
        return self.scanner.total_duration

    @property
    def condition_names(self) -> List[str]:
        return [c.name for c in self.conditions]

    @property
    def condition_labels(self) -> List[str]:
        return [c.label or c.name for c in self.conditions]

    @property
    def durations(self) -> List[float]:
        return [c.duration for c in self.conditions]

    @property
    def mean_event_duration(self) -> float:
        """Average event duration across conditions."""
        d = self.durations
        return sum(d) / len(d) if d else 1.0

    def n_events_per_condition(
        self,
        override_n: Optional[int] = None,
    ) -> List[int]:
        """Compute event counts from constraints or frequency weights.

        Parameters
        ----------
        override_n : int, optional
            If given, use this count for every condition (used by
            the AUTO mode sweeper).
        """
        c = self.constraints

        # AUTO mode with explicit override
        if override_n is not None and override_n > 0:
            return [override_n] * self.n_conditions

        # MANUAL mode with explicit per-condition
        if c.n_events_per_condition > 0:
            return [c.n_events_per_condition] * self.n_conditions

        # Derive from total_events + frequency
        total = c.total_events if c.total_events > 0 else 100
        freqs = [cond.frequency for cond in self.conditions]
        s = sum(freqs)
        counts = [max(1, int(round(total * f / s))) for f in freqs]
        diff = total - sum(counts)
        for i in range(abs(diff)):
            counts[i % len(counts)] += 1 if diff > 0 else -1
        return counts

    def feasible_event_range(self) -> tuple[int, int, int]:
        """Return ``(min_n, max_n, step)`` for the AUTO sweeper."""
        c = self.constraints
        lo = max(2, c.auto_min_events)
        hi = c.auto_upper_bound(
            self.total_duration,
            self.n_conditions,
            self.mean_event_duration,
        )
        step = max(1, c.auto_step)
        return lo, hi, step

    def validate(self) -> List[str]:
        """Return list of validation warnings (empty = OK)."""
        warnings: List[str] = []
        if not self.conditions:
            warnings.append("No conditions defined.")
        self.scanner.validate()

        if not self.constraints.is_auto:
            n_per = self.n_events_per_condition()
            total_stim = sum(
                n_per[i] * self.conditions[i].duration
                for i in range(self.n_conditions)
            )
            if total_stim >= self.total_duration * 0.90:
                warnings.append(
                    f"Stimulation ({total_stim:.0f}s) occupies >90% "
                    f"of scan time ({self.total_duration:.0f}s)."
                )
        else:
            lo, hi, _ = self.feasible_event_range()
            if lo >= hi:
                warnings.append(
                    f"AUTO mode: search range [{lo}, {hi}] is empty or "
                    "inverted — check min_isi / durations."
                )
        return warnings