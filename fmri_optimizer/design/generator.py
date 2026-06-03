"""
Design generation engine.

Supports event-related, block, and mixed designs with flexible
constraint handling and null-event insertion.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from fmri_optimizer.core.types import DesignCandidate, Event, NullEvent
from fmri_optimizer.core.protocol import Protocol
from fmri_optimizer.design.sequence import (
    random_sequence,
    no_repeat_sequence,
    counterbalanced_sequence,
    block_sequence,
)
from fmri_optimizer.design.timing import distribute_null_time


class DesignGenerator:
    """Generate design candidates from a protocol specification.

    Parameters
    ----------
    protocol : Protocol
        Complete protocol definition.
    """

    def __init__(self, protocol: Protocol) -> None:
        self.proto = protocol

    # ── public API ───────────────────────────────────────────────

    def generate(
        self,
        seed: Optional[int] = None,
        override_n: Optional[int] = None,
    ) -> DesignCandidate:
        """Generate one random design candidate.

        Parameters
        ----------
        seed : int, optional
            RNG seed for reproducibility.
        override_n : int, optional
            If given, force this many events per condition (for AUTO
            mode sweeping).

        Returns
        -------
        DesignCandidate
        """
        if seed is not None:
            np.random.seed(seed)

        dt = self.proto.design_type
        if dt == "event_related":
            return self._generate_event_related(seed, override_n)
        elif dt == "block":
            return self._generate_block(seed)
        elif dt == "mixed":
            return self._generate_mixed(seed)
        else:
            raise ValueError(f"Unknown design type: {dt}")

    # ── event-related ────────────────────────────────────────────

    def _generate_event_related(
        self,
        seed: Optional[int],
        override_n: Optional[int] = None,
    ) -> DesignCandidate:
        p = self.proto
        c = p.constraints
        n_per = p.n_events_per_condition(override_n=override_n)
        n_cond = p.n_conditions
        n_events = sum(n_per)
        total_time = p.total_duration
        ter = p.scanner.oversampling

        # Add null events
        n_null = int(round(n_events * p.null_fraction))

        # Compute minimum time needed
        total_stim = sum(n_per[i] * p.conditions[i].duration for i in range(n_cond))
        min_isi_total = n_events * c.min_isi
        total_null_time = total_time - total_stim - min_isi_total

        if total_null_time < 0:
            raise ValueError(
                f"Insufficient time: stimulation ({total_stim:.1f}s) + "
                f"min ISI ({min_isi_total:.1f}s) = "
                f"{total_stim + min_isi_total:.1f}s > {total_time:.1f}s"
            )

        # Condition sequence
        if c.counterbalance_order > 0 and not c.no_immediate_repeat:
            cond_seq = counterbalanced_sequence(n_cond, n_events, c.counterbalance_order)
        elif c.no_immediate_repeat:
            cond_seq = no_repeat_sequence(n_per)
        else:
            cond_seq = random_sequence(n_per)

        # Time allocation
        n_gaps = n_events + 1
        gaps = distribute_null_time(total_null_time, n_gaps, ter, c)

        # Build events
        events: List[Event] = []
        null_events: List[NullEvent] = []
        t = gaps[0]

        for i, cond in enumerate(cond_seq):
            dur = p.conditions[cond].duration
            events.append(Event(
                onset=round(t, 6),
                condition_index=cond,
                duration=dur,
            ))
            t += dur + c.min_isi + gaps[i + 1]

        # Insert explicit null events in large gaps
        sorted_ev = sorted(events, key=lambda e: e.onset)
        for i in range(len(sorted_ev) - 1):
            gap_start = sorted_ev[i].onset + sorted_ev[i].duration
            gap_end = sorted_ev[i + 1].onset
            gap_dur = gap_end - gap_start
            if gap_dur > c.min_isi * 2:
                null_events.append(NullEvent(
                    onset=gap_start + c.min_isi * 0.5,
                    duration=gap_dur - c.min_isi,
                ))

        return DesignCandidate(events=events, null_events=null_events, seed=seed)

    # ── block ────────────────────────────────────────────────────

    def _generate_block(self, seed: Optional[int]) -> DesignCandidate:
        p = self.proto
        c = p.constraints
        n_cond = p.n_conditions

        blk_seq = block_sequence(
            n_cond,
            c.blocks_per_condition,
            no_repeat=c.no_immediate_repeat,
        )

        events: List[Event] = []
        t = 5.0  # initial rest

        for cond in blk_seq:
            events.append(Event(
                onset=round(t, 6),
                condition_index=cond,
                duration=c.block_duration,
            ))
            t += c.block_duration + c.rest_between_blocks

        return DesignCandidate(events=events, seed=seed)

    # ── mixed ────────────────────────────────────────────────────

    def _generate_mixed(self, seed: Optional[int]) -> DesignCandidate:
        """Mixed design: blocks containing rapid event-related trials."""
        p = self.proto
        c = p.constraints
        n_cond = p.n_conditions

        blk_seq = block_sequence(
            n_cond,
            c.blocks_per_condition,
            no_repeat=c.no_immediate_repeat,
        )

        events: List[Event] = []
        t = 5.0

        for cond in blk_seq:
            block_end = t + c.block_duration
            n_trials = max(1, int(c.block_duration / (
                p.conditions[cond].duration + c.min_isi
            )))
            trial_isi = c.block_duration / n_trials

            for trial in range(n_trials):
                onset = t + trial * trial_isi
                if onset + p.conditions[cond].duration <= block_end:
                    events.append(Event(
                        onset=round(onset, 6),
                        condition_index=cond,
                        duration=p.conditions[cond].duration,
                    ))

            t = block_end + c.rest_between_blocks

        return DesignCandidate(events=events, seed=seed)