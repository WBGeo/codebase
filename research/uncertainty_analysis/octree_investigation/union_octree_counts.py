"""
Ensemble counts on an octree grid: a shared ("union") octree (investigation, stage 2).

Every realization on an ``OctreeGrid`` has its own leaves (refinement follows its own
surfaces), so per-cell arrays of different realizations cannot be added directly. They
share the cell hierarchy, though: a leaf ``(level, i, j, k)`` covers an aligned block of
finest cells. Numbered along a Z-order (Morton) curve inside each base block, that block
is one contiguous interval ``[start, end)`` of finest-cell numbers, so a realization's
leaves are a partition of ``[0, n_finest)`` into intervals.

The common refinement of two such partitions is the union of their interval starts:
because aligned octree intervals are either nested or disjoint, every interval of the
union is a leaf of one of the two octrees (the finer one there). ``UnionOctreeCounts``
keeps such a union octree with a count per unit and interval; each realization adds its
starts and one count per interval. Exact (relative to each realization's own octree,
in which a leaf has one unit), and its size grows with the zone where the realizations
differ in refinement, not with the finest grid.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import numpy.typing as npt

from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeCells, OctreeGrid


def _interleave(local: npt.NDArray[np.int64], n_bits: int) -> npt.NDArray[np.int64]:
    """Morton code of local integer coordinates (N, 3), x in the highest bit of each triple."""
    code = np.zeros(local.shape[0], dtype=np.int64)
    for b in range(n_bits):
        code |= ((local[:, 0] >> b) & 1) << (3 * b + 2)
        code |= ((local[:, 1] >> b) & 1) << (3 * b + 1)
        code |= ((local[:, 2] >> b) & 1) << (3 * b)
    return code


def _deinterleave(code: npt.NDArray[np.int64], n_bits: int) -> npt.NDArray[np.int64]:
    """Inverse of :func:`_interleave`."""
    local = np.zeros((code.shape[0], 3), dtype=np.int64)
    for b in range(n_bits):
        local[:, 0] |= ((code >> (3 * b + 2)) & 1) << b
        local[:, 1] |= ((code >> (3 * b + 1)) & 1) << b
        local[:, 2] |= ((code >> (3 * b)) & 1) << b
    return local


def leaf_intervals(grid: OctreeGrid, cells: OctreeCells) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """
    Finest-cell interval ``[start, end)`` of every leaf, in the order of ``cells``.

    The finest cells are numbered base block by base block (row-major), and inside a
    base block along the Morton curve at ``max_level``.
    """
    m = grid.max_level
    level = cells.level.astype(np.int64)
    ijk = cells.ijk.astype(np.int64)
    root_ijk = ijk >> level[:, None]
    local = ijk - (root_ijk << level[:, None])
    base = np.array(grid.base_resolution, dtype=np.int64)
    root = (root_ijk[:, 0] * base[1] + root_ijk[:, 1]) * base[2] + root_ijk[:, 2]
    shift = 3 * (m - level)
    start = root * (8 ** m) + (_interleave(local, m) << shift)
    return start, start + (np.int64(1) << shift)


class UnionOctreeCounts:
    """
    Counts per unit on the union of the realizations' octrees.

    Args:
        grid: The OctreeGrid all realizations were computed on.
        unit_names: Name of each lithology id, index = id.
    """

    def __init__(self, grid: OctreeGrid, unit_names: Sequence[str]) -> None:
        self.grid = grid
        self.unit_names = list(unit_names)
        n_roots = int(np.prod(grid.base_resolution))
        self.n_finest = n_roots * 8 ** grid.max_level
        # Start: the base blocks, nothing counted yet.
        self.starts = np.arange(n_roots, dtype=np.int64) * 8 ** grid.max_level
        self.counts = np.zeros((n_roots, len(self.unit_names)), dtype=np.int32)
        self.n_realizations = 0

    def update(self, cells: OctreeCells, lith_block: npt.ArrayLike) -> None:
        """Add one realization: its leaves and its lithology id per leaf."""
        lith = np.asarray(lith_block).astype(np.int64).reshape(-1)
        if lith.shape[0] != len(cells):
            raise ValueError(f"lith_block has {lith.shape[0]} values for {len(cells)} cells.")
        start, end = leaf_intervals(self.grid, cells)
        order = np.argsort(start)
        start, end, lith = start[order], end[order], lith[order]
        if start[0] != 0 or end[-1] != self.n_finest or np.any(start[1:] != end[:-1]):
            raise ValueError("The cells do not tile the grid.")
        merged = np.union1d(self.starts, start)
        counts = self.counts[np.searchsorted(self.starts, merged, side="right") - 1]
        label = lith[np.searchsorted(start, merged, side="right") - 1]
        counts[np.arange(merged.shape[0]), label] += 1
        self.starts, self.counts = merged, counts
        self.n_realizations += 1

    # --- the union octree as ordinary octree cells -------------------------------------------

    def interval_lengths(self) -> npt.NDArray[np.int64]:
        return np.diff(np.append(self.starts, self.n_finest))

    def cells(self) -> OctreeCells:
        """The union octree as OctreeCells (same order as the counts)."""
        m = self.grid.max_level
        length = self.interval_lengths()
        level = m - (np.log2(length).round().astype(np.int64) // 3)
        root = self.starts // (8 ** m)
        local = _deinterleave((self.starts % (8 ** m)) >> (3 * (m - level)), m)
        base = np.array(self.grid.base_resolution, dtype=np.int64)
        root_ijk = np.stack([root // (base[1] * base[2]), (root // base[2]) % base[1], root % base[2]], axis=1)
        ijk = (root_ijk << level[:, None]) + local
        return OctreeCells(level=level.astype(np.uint8), ijk=ijk.astype(np.int32))

    def volumes(self) -> npt.NDArray[np.float64]:
        """Volume of each union cell."""
        return self.interval_lengths() * float(np.prod(self.grid.finest_spacing))

    # --- statistics (as in StructuralEnsembleAccumulator) ------------------------------------

    def probability(self) -> npt.NDArray[np.float64]:
        return self.counts / self.n_realizations

    def entropy(self) -> npt.NDArray[np.float64]:
        p = self.probability()
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(p > 0, -p * np.log2(p), 0.0).sum(axis=1)

    def mean_entropy(self) -> float:
        """Volume-weighted mean entropy over the model, in bits."""
        w = self.volumes()
        return float((self.entropy() * w).sum() / w.sum())
