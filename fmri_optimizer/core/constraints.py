"""Design constraint definitions with manual/auto event-count modes."""

from __future__ import annotations

import dataclasses as dc
import enum
from typing import List


class EventCountMode(enum.Enum):
    """How the number of events is determined.

    MANUAL : the user specifies a fixed count per condition.
    AUTO   : the optimiser searches for the count that maximises
             statistical power within the available scan time.
    """
    MANUAL = "manual"
    AUTO = "auto"


@dc.dataclass
class DesignConstraints:
    """Temporal and sequential constraints for design generation.

    Parameters
    ----------
    event_count_mode : EventCountMode
        ``MANUAL`` → use *n_events_per_condition* as-is.
        ``AUTO``   → the optimiser sweeps over plausible counts.
    n_events_per_condition : int
        Fixed count per condition (used when mode is MANUAL, 0 = derive
        from ``total_events``).
    total_events : int
        Total event count across conditions (fallback for MANUAL mode).
    auto_min_events : int
        Lower bound of the search range in AUTO mode.
    auto_max_events : int
        Upper bound of the search range in AUTO mode (0 = computed from
        scan duration and min_isi).
    auto_step : int
        Step size when sweeping event counts in AUTO mode.
    min_isi, max_isi : float
        Minimum / maximum inter-stimulus interval (seconds).
    no_immediate_repeat : bool
        Forbid two consecutive events of the same condition.
    max_consecutive : int
        Maximum consecutive events of any single condition (0 = no limit).
    isi_distribution : str
        ``"exponential"`` | ``"uniform"`` | ``"geometric"`` | ``"fixed"``.
    isi_mean : float
        Target mean ISI (for exponential / geometric distributions).
    jitter_min, jitter_max : float
        Additional jitter range (seconds, added on top of ISI).
    counterbalance_order : int
        Order of counterbalancing (1 = first-order, 0 = none).
    enforce_balance : bool
        Enforce equal distribution across temporal quarters.
    block_duration : float
        Duration of each block (only for block / mixed designs).
    blocks_per_condition : int
        Number of blocks per condition.
    rest_between_blocks : float
        Rest duration between blocks.
    """

    # ── Event-count mode ─────────────────────────────────────────
    event_count_mode: EventCountMode = EventCountMode.MANUAL

    n_events_per_condition: int = 25
    total_events: int = 100

    auto_min_events: int = 10
    auto_max_events: int = 0      # 0 = auto-compute from scan time
    auto_step: int = 5

    # ── ISI ──────────────────────────────────────────────────────
    min_isi: float = 2.0
    max_isi: float = 20.0
    isi_mean: float = 6.0
    isi_distribution: str = "exponential"

    # ── Jitter ───────────────────────────────────────────────────
    jitter_min: float = 0.0
    jitter_max: float = 0.0

    # ── Sequence ─────────────────────────────────────────────────
    no_immediate_repeat: bool = True
    max_consecutive: int = 0
    counterbalance_order: int = 1
    enforce_balance: bool = False

    # ── Block-specific ───────────────────────────────────────────
    block_duration: float = 20.0
    blocks_per_condition: int = 5
    rest_between_blocks: float = 15.0

    # ── Helpers ──────────────────────────────────────────────────

    @property
    def is_auto(self) -> bool:
        """True when the optimiser should sweep event counts."""
        return self.event_count_mode == EventCountMode.AUTO

    def auto_upper_bound(
        self,
        total_time: float,
        n_conditions: int,
        event_duration: float,
    ) -> int:
        """Compute the maximum feasible event count per condition.

        Ensures ``n_cond × n × (dur + min_isi) ≤ total_time``.
        """
        if self.auto_max_events > 0:
            return self.auto_max_events
        slot = event_duration + self.min_isi
        if slot <= 0 or n_conditions <= 0:
            return 50
        return max(
            self.auto_min_events,
            int(total_time / (n_conditions * slot)),
        )

    def validate(self) -> List[str]:
        """Return list of warnings."""
        w: List[str] = []
        if self.min_isi < 0:
            w.append("min_isi must be non-negative.")
        if self.max_isi < self.min_isi:
            w.append("max_isi < min_isi — impossible constraint.")
        if self.isi_mean < self.min_isi:
            w.append("isi_mean < min_isi — distribution will be clipped.")
        if self.is_auto and self.auto_min_events < 2:
            w.append("auto_min_events should be ≥ 2.")
        if self.is_auto and self.auto_step < 1:
            w.append("auto_step must be ≥ 1.")
        return w