"""Sample uniqueness weights (AFML) for overlapping triple-barrier labels."""

from __future__ import annotations

import numpy as np


def label_uniqueness(bar_id: np.ndarray, t1_bar_id: np.ndarray) -> np.ndarray:
    """AFML-style average uniqueness over concurrent [bar_id, t1_bar_id] intervals."""
    starts = bar_id.astype(int)
    ends = t1_bar_id.astype(int)
    if len(starts) == 0:
        return np.asarray([], dtype=float)
    conc = np.zeros(int(ends.max()) + 1, dtype=float)
    for s, e in zip(starts, ends):
        if e < s:
            e = s
        conc[s : e + 1] += 1.0
    uniq = np.empty(len(starts), dtype=float)
    for i, (s, e) in enumerate(zip(starts, ends)):
        if e < s:
            e = s
        c = conc[s : e + 1]
        uniq[i] = float(np.mean(1.0 / np.maximum(c, 1.0)))
    return uniq


def sample_weights_from_uniqueness(uniq: np.ndarray) -> np.ndarray:
    """Normalize uniqueness to mean 1 for RF sample_weight."""
    if len(uniq) == 0:
        return uniq
    mu = float(np.mean(uniq))
    if mu <= 0:
        return np.ones_like(uniq, dtype=float)
    return uniq / mu
