"""
Octree helpers for ensembles: leaves as intervals of finest cells, and their union.

Every realization on an ``OctreeGrid`` has its own leaves (refinement follows its own
surfaces), but all share the cell hierarchy of the grid. A leaf ``(level, i, j, k)``
covers an aligned block of finest cells. Numbered along a Z-order (Morton) curve inside
each base block (base blocks in row-major order), that block is one contiguous interval
``[start, end)`` of finest-cell numbers, so the leaves of a realization are a partition
of ``[0, n_finest)`` into intervals.

The common refinement of several realizations ("union octree") is the union of their
interval starts: aligned octree intervals are either nested or disjoint, so every
interval of the union is a leaf of one of the octrees (the finest one there). Counts of
an ensemble are kept on the union octree; it stays small because it is only fine where
some realization was refined (investigation: research/uncertainty_analysis/octree_investigation).

A realization is stored compactly as the levels and values of its leaves in Morton
order: the levels alone define the tiling (each start is the sum of the previous lengths).
"""

from __future__ import annotations

import zlib
from typing import Tuple

import numpy as np
import numpy.typing as npt

from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeCells, OctreeGrid

IntArray = npt.NDArray[np.int64]


def _interleave(local: IntArray, n_bits: int) -> IntArray:
    """Morton code of local integer coordinates (N, 3), x in the highest bit of each triple."""
    code = np.zeros(local.shape[0], dtype=np.int64)
    for b in range(n_bits):
        code |= ((local[:, 0] >> b) & 1) << (3 * b + 2)
        code |= ((local[:, 1] >> b) & 1) << (3 * b + 1)
        code |= ((local[:, 2] >> b) & 1) << (3 * b)
    return code


def _deinterleave(code: IntArray, n_bits: int) -> IntArray:
    """Inverse of :func:`_interleave`."""
    local = np.zeros((code.shape[0], 3), dtype=np.int64)
    for b in range(n_bits):
        local[:, 0] |= ((code >> (3 * b + 2)) & 1) << b
        local[:, 1] |= ((code >> (3 * b + 1)) & 1) << b
        local[:, 2] |= ((code >> (3 * b)) & 1) << b
    return local


def n_finest_cells(grid: OctreeGrid) -> int:
    """Number of max-level cells of the grid."""
    return int(np.prod(grid.base_resolution)) * 8 ** grid.max_level


def base_block_starts(grid: OctreeGrid) -> IntArray:
    """Interval starts of the base blocks: the coarsest possible tiling."""
    return np.arange(int(np.prod(grid.base_resolution)), dtype=np.int64) * 8 ** grid.max_level


def leaf_intervals(grid: OctreeGrid, cells: OctreeCells) -> Tuple[IntArray, IntArray]:
    """Finest-cell interval ``[start, end)`` of every leaf, in the order of ``cells``."""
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


def sorted_leaves(grid: OctreeGrid, cells: OctreeCells) -> Tuple[IntArray, IntArray]:
    """
    Starts of the leaves sorted along the Morton curve, and the order that sorts them.

    Raises:
        ValueError: If the cells do not tile the grid's extent.
    """
    start, end = leaf_intervals(grid, cells)
    order = np.argsort(start, kind="stable")
    start, end = start[order], end[order]
    if start.size == 0 or start[0] != 0 or end[-1] != n_finest_cells(grid) or np.any(start[1:] != end[:-1]):
        raise ValueError("The octree cells do not tile the grid.")
    return start, order


def cells_from_starts(grid: OctreeGrid, starts: IntArray) -> OctreeCells:
    """The leaves of a tiling given by its sorted interval starts."""
    m = grid.max_level
    length = np.diff(np.append(starts, n_finest_cells(grid)))
    level = m - (np.log2(length).round().astype(np.int64) // 3)
    root = starts // (8 ** m)
    local = _deinterleave((starts % (8 ** m)) >> (3 * (m - level)), m)
    base = np.array(grid.base_resolution, dtype=np.int64)
    root_ijk = np.stack([root // (base[1] * base[2]), (root // base[2]) % base[1], root % base[2]], axis=1)
    ijk = (root_ijk << level[:, None]) + local
    return OctreeCells(level=level.astype(np.uint8), ijk=ijk.astype(np.int32))


def values_on(target_starts: IntArray, source_starts: IntArray, source_values: np.ndarray) -> np.ndarray:
    """
    Values of a coarser (or equal) tiling on a finer one.

    Every target interval lies inside exactly one source interval when the target tiling
    refines the source tiling; it takes that interval's value (rows of ``source_values``).
    """
    return source_values[np.searchsorted(source_starts, target_starts, side="right") - 1]


def finest_cell_volume(grid: OctreeGrid) -> float:
    return float(np.prod(grid.finest_spacing))


def volumes_from_starts(grid: OctreeGrid, starts: IntArray) -> npt.NDArray[np.float64]:
    """Volume of every interval of a tiling."""
    return np.diff(np.append(starts, n_finest_cells(grid))) * finest_cell_volume(grid)


def encode_leaves(grid: OctreeGrid, cells: OctreeCells, values: npt.ArrayLike) -> bytes:
    """
    One realization in compact form: level and value (0..255) per leaf, in Morton order,
    compressed with zlib.
    """
    values = np.asarray(values).reshape(-1)
    if values.shape[0] != len(cells):
        raise ValueError(f"{values.shape[0]} values for {len(cells)} cells.")
    if values.size and (values.min() < 0 or values.max() > 255):
        raise ValueError("Only values 0..255 can be stored compactly.")
    _, order = sorted_leaves(grid, cells)
    raw = cells.level[order].astype(np.uint8).tobytes() + values[order].astype(np.uint8).tobytes()
    return zlib.compress(raw, 6)


def decode_leaves(grid: OctreeGrid, blob: bytes) -> Tuple[IntArray, npt.NDArray[np.uint8]]:
    """Inverse of :func:`encode_leaves`: the sorted interval starts and the value per leaf."""
    raw = np.frombuffer(zlib.decompress(blob), dtype=np.uint8)
    n = raw.size // 2
    level, values = raw[:n].astype(np.int64), raw[n:]
    length = np.int64(1) << (3 * (grid.max_level - level))
    starts = np.concatenate([[0], np.cumsum(length)[:-1]]).astype(np.int64)
    return starts, values
