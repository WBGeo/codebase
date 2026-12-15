"""
Statistics of an ensemble of structural models, from per-cell counts.

The counts array has one row per cell and one column per unit: how many realizations
had that unit in that cell. From it, per cell:

- the probability of each unit;
- the information (Shannon) entropy in bits, H = -sum p log2 p (Wellmann &
  Regenauer-Lieb 2012): 0 where all realizations agree, log2(n_units) at most;
- the cardinality (number of different units that occur);
- the most likely unit (note: this "model" is not itself a valid realization).

The functions work for any grid: the cells may be those of a Regular Grid (in the order
of ``lith_block.ravel()``) or the union octree of an ensemble on an Octree Grid (then pass
the cell volumes to the means).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt


def probability(counts: npt.NDArray[np.integer], n_realizations: int) -> npt.NDArray[np.float64]:
    """Probability of each unit per cell, shape (n_cells, n_units)."""
    if n_realizations <= 0:
        raise ValueError("The ensemble has no realizations yet.")
    return counts / n_realizations


def entropy(counts: npt.NDArray[np.integer], n_realizations: int, normalized: bool = False) -> npt.NDArray[np.float64]:
    """
    Information entropy per cell in bits, shape (n_cells,). With ``normalized`` divided by
    log2(n_units), so that 1 means all units equally likely.
    """
    p = probability(counts, n_realizations)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(p > 0, -p * np.log2(p), 0.0).sum(axis=1)
    n_units = counts.shape[1]
    if normalized and n_units > 1:
        h = h / np.log2(n_units)
    return h


def cardinality(counts: npt.NDArray[np.integer]) -> npt.NDArray[np.int64]:
    """Number of different units per cell."""
    return (counts > 0).sum(axis=1)


def most_likely_unit(counts: npt.NDArray[np.integer]) -> npt.NDArray[np.int64]:
    """Most frequent unit per cell (not itself a valid realization)."""
    return counts.argmax(axis=1)


def weighted_mean(values: npt.ArrayLike, weights: Optional[npt.ArrayLike] = None) -> float:
    """Mean over the cells, weighted by cell volume if given (needed on an Octree Grid)."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if weights is None:
        return float(values.mean())
    w = np.asarray(weights, dtype=float).reshape(-1)
    return float((values * w).sum() / w.sum())


def medoid_index(stack: npt.NDArray[np.integer], weights: Optional[npt.ArrayLike] = None) -> int:
    """
    Row of the medoid realization in ``stack`` (n_realizations, n_cells): the one with the
    smallest summed difference to all others, the difference being the (volume-weighted)
    share of cells with another unit. Unlike the most likely unit it is a real
    realization. Cost grows with the square of the number of realizations.
    """
    n = stack.shape[0]
    if n == 0:
        raise ValueError("The ensemble has no realizations yet.")
    w = None if weights is None else np.asarray(weights, dtype=float).reshape(-1) / float(np.sum(weights))
    totals = np.zeros(n)
    for i in range(n):
        differs = stack != stack[i]
        totals[i] = (differs.mean(axis=1) if w is None else differs @ w).sum()
    return int(totals.argmin())
