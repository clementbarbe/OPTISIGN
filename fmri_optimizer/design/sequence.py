"""
Condition-sequence generation algorithms.

Includes unconstrained random, no-repeat greedy, m-sequence,
and de-Bruijn counterbalanced generators.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


def random_sequence(n_per_cond: List[int]) -> List[int]:
    """Plain random permutation of condition indices."""
    seq: List[int] = []
    for c, n in enumerate(n_per_cond):
        seq.extend([c] * n)
    np.random.shuffle(seq)
    return seq


def no_repeat_sequence(
    n_per_cond: List[int],
    max_attempts: int = 500,
) -> List[int]:
    """Generate a permutation with no two consecutive identical conditions.

    Uses a greedy heuristic that prioritises the most-frequent
    remaining condition to prevent dead-ends.

    Raises
    ------
    RuntimeError
        If the constraint cannot be satisfied within *max_attempts* tries.
    ValueError
        If the constraint is mathematically impossible.
    """
    n_cond = len(n_per_cond)
    n_total = sum(n_per_cond)

    if max(n_per_cond) > (n_total + 1) // 2:
        raise ValueError(
            f"Impossible: max(n_per_cond)={max(n_per_cond)} > "
            f"ceil(total/2)={(n_total + 1) // 2}."
        )

    for _ in range(max_attempts):
        remaining = list(n_per_cond)
        sequence: List[int] = []
        prev = -1
        ok = True

        for pos in range(n_total):
            candidates = [
                c for c in range(n_cond)
                if c != prev and remaining[c] > 0
            ]
            if not candidates:
                ok = False
                break

            weights = np.array([remaining[c] for c in candidates], dtype=float)
            left = n_total - pos
            for k, c in enumerate(candidates):
                if remaining[c] > left / 2:
                    weights[k] *= 3.0
            weights /= weights.sum()

            chosen = int(np.random.choice(candidates, p=weights))
            sequence.append(chosen)
            remaining[chosen] -= 1
            prev = chosen

        if ok and sum(remaining) == 0:
            return sequence

    raise RuntimeError(
        f"Failed to generate no-repeat sequence after {max_attempts} attempts."
    )


def counterbalanced_sequence(
    n_cond: int,
    n_events: int,
    order: int = 1,
    max_attempts: int = 1000,
) -> List[int]:
    """Generate a sequence with first-order counterbalancing.

    Every transition i → j appears approximately equally often.
    Falls back to no-repeat if perfect counterbalancing is impossible.
    """
    n_transitions = n_cond * (n_cond - 1)  # excluding self-transitions
    target_each = max(1, (n_events - 1) // n_transitions)

    for _ in range(max_attempts):
        seq = list(np.random.choice(n_cond, size=n_events))

        # Count transitions
        trans = np.zeros((n_cond, n_cond), dtype=int)
        for i in range(len(seq) - 1):
            trans[seq[i], seq[i + 1]] += 1

        # Check self-transitions
        if np.trace(trans) > 0 and order >= 1:
            continue

        # Check balance (off-diagonal uniformity)
        off_diag = trans[~np.eye(n_cond, dtype=bool)]
        if off_diag.std() <= 1.5:
            return seq

    # Fallback
    n_per = [n_events // n_cond] * n_cond
    for i in range(n_events - sum(n_per)):
        n_per[i] += 1
    return no_repeat_sequence(n_per)


def block_sequence(
    n_cond: int,
    blocks_per_cond: int,
    no_repeat: bool = True,
) -> List[int]:
    """Generate a block ordering (each entry = one block)."""
    seq: List[int] = []
    for c in range(n_cond):
        seq.extend([c] * blocks_per_cond)

    if no_repeat:
        return no_repeat_sequence([blocks_per_cond] * n_cond)
    np.random.shuffle(seq)
    return seq