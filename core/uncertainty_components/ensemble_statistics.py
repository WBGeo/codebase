"""
Statistics of an ensemble of structural models.

``StructuralEnsembleAccumulator`` collects one lithology block per realization and
keeps only what the statistics need: a count array of shape (n_cells, n_units), so the
memory does not grow with the number of realizations. Optionally it also keeps the
lithology blocks themselves as uint8 (for the medoid, spaghetti plots and later
measures that need the single realizations).

From the counts it derives, per cell:
- the probability of each unit;
- the information (Shannon) entropy in bits, H = -sum p log2 p (Wellmann & Regenauer-Lieb
  2012): 0 where all realizations agree, log2(n_units) at most;
- the cardinality (number of different units that occur);
- the most likely unit (note: this "model" is not itself a valid realization).

It works for both grids: the lithology blocks may have any shape, e.g. (nx, ny, nz)
on a Regular Grid or (n_cells,) on an Octree Grid, as long as all realizations use
the same grid.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt


class StructuralEnsembleAccumulator:
    """
    Running statistics of lithology blocks of an ensemble.

    Args:
        unit_names: Name of each lithology id, index = id (e.g. ["basement", "rock1", ...]).
        grid_shape: Shape of the lithology block, e.g. (nx, ny, nz) or (n_cells,).
        keep_realizations: Also keep every lithology block (uint8), for the medoid and
            spaghetti plots. Costs n_cells bytes per realization.
    """

    def __init__(self, unit_names: Sequence[str], grid_shape: Tuple[int, ...],
                 keep_realizations: bool = False) -> None:
        if len(unit_names) > 255:
            raise ValueError("At most 255 units are supported.")
        self.unit_names: List[str] = list(unit_names)
        self.grid_shape: Tuple[int, ...] = tuple(int(n) for n in grid_shape)
        self.n_cells: int = int(np.prod(self.grid_shape))
        self.counts: npt.NDArray[np.int32] = np.zeros((self.n_cells, len(self.unit_names)), dtype=np.int32)
        self.n_realizations: int = 0
        self.keep_realizations = keep_realizations
        self._realizations: List[npt.NDArray[np.uint8]] = []

    def update(self, lith_block: npt.ArrayLike) -> None:
        """Add the lithology block of one realization."""
        block = np.asarray(lith_block)
        if block.shape != self.grid_shape:
            raise ValueError(f"Lithology block has shape {block.shape}, expected {self.grid_shape}.")
        ids = block.reshape(-1).astype(np.int64)
        if ids.min() < 0 or ids.max() >= len(self.unit_names):
            raise ValueError(f"Lithology ids must be in 0..{len(self.unit_names) - 1}, "
                             f"got {ids.min()}..{ids.max()}.")
        self.counts[np.arange(self.n_cells), ids] += 1
        self.n_realizations += 1
        if self.keep_realizations:
            self._realizations.append(ids.astype(np.uint8))

    def _check_not_empty(self) -> None:
        if self.n_realizations == 0:
            raise ValueError("The ensemble has no realizations yet.")

    def probability(self, unit: Optional[int] = None) -> np.ndarray:
        """
        Probability of each unit per cell, shape grid_shape + (n_units,); or of one unit
        (lithology id), shape grid_shape.
        """
        self._check_not_empty()
        p = self.counts / self.n_realizations
        if unit is not None:
            return p[:, unit].reshape(self.grid_shape)
        return p.reshape(self.grid_shape + (len(self.unit_names),))

    def entropy(self, normalized: bool = False) -> np.ndarray:
        """
        Information entropy per cell in bits. With ``normalized`` divided by log2(n_units),
        so that 1 means all units equally likely.
        """
        self._check_not_empty()
        p = self.counts / self.n_realizations
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, -p * np.log2(p), 0.0)
        h = terms.sum(axis=1)
        if normalized and len(self.unit_names) > 1:
            h = h / np.log2(len(self.unit_names))
        return h.reshape(self.grid_shape)

    def cardinality(self) -> np.ndarray:
        """Number of different units per cell."""
        self._check_not_empty()
        return (self.counts > 0).sum(axis=1).reshape(self.grid_shape)

    def most_likely_unit(self) -> np.ndarray:
        """Most frequent unit per cell (not itself a valid realization)."""
        self._check_not_empty()
        return self.counts.argmax(axis=1).reshape(self.grid_shape)

    def mean_entropy(self, cell_volumes: Optional[npt.ArrayLike] = None) -> float:
        """Mean entropy over the model in bits, weighted by cell volume if given (e.g. for an Octree Grid)."""
        h = self.entropy().reshape(-1)
        if cell_volumes is None:
            return float(h.mean())
        w = np.asarray(cell_volumes, dtype=float).reshape(-1)
        return float((h * w).sum() / w.sum())

    def realizations(self) -> np.ndarray:
        """All kept lithology blocks, shape (n_realizations,) + grid_shape."""
        if not self.keep_realizations:
            raise ValueError("Realizations were not kept (keep_realizations=False).")
        self._check_not_empty()
        return np.stack(self._realizations).reshape((self.n_realizations,) + self.grid_shape)

    def medoid_index(self) -> int:
        """
        Index of the medoid realization: the one with the smallest summed difference
        (share of cells with another unit) to all others. Unlike the most likely unit,
        it is a real realization. Cost grows with the square of the ensemble size.
        """
        stack = self.realizations().reshape(self.n_realizations, -1)
        totals = np.zeros(self.n_realizations)
        for i in range(self.n_realizations):
            totals[i] = (stack != stack[i]).mean(axis=1).sum()
        return int(totals.argmin())
