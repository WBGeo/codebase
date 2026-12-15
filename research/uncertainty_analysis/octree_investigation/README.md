# Octree ensembles: investigation (stage 2, 2026-12-15)

> The union octree and the compact encoding are now in `core/uncertainty_components/octree_union.py`
> and used by `StructuralModelEnsemble`. The files here are kept as the record of the investigation.

**Question:** how to add up an ensemble of structural models on an `OctreeGrid`? Every
realization refines along its own surfaces, so per-cell arrays of different realizations
don't line up.

## Approach: counts on a union octree

All realizations share the cell hierarchy of the grid (base blocks, levels). A leaf
`(level, i, j, k)` covers an aligned block of finest cells. When the finest cells are
numbered along a Z-order (Morton) curve inside each base block, that block is one
contiguous interval `[start, end)` of finest-cell numbers.

So a realization is a partition of `[0, n_finest)` into intervals. The common refinement
of two realizations is the union of their interval starts: aligned octree intervals are
either nested or disjoint, so each interval of the union is a leaf of one of the two
octrees (the finer one there).

`UnionOctreeCounts` (`union_octree_counts.py`) keeps this union octree with one count per
unit and cell. Each realization adds:
- its starts (`np.union1d`);
- one count per cell, carried over with `np.searchsorted`.

The union converts back to ordinary `OctreeCells`, so `to_regular`, the section plots and
the VTK export of the octree path can be reused.

**Exact** relative to each realization's own octree, i.e. at the accuracy of the
deterministic model: a stored leaf has one unit by construction, since coarsening checks
27 lattice points.

**Compact storage of one realization:** with the leaves sorted along the Morton curve, the
sequence of levels alone defines the tiling (each start = sum of the previous lengths). So
a realization is stored as level + lithology per leaf (2 bytes per leaf), then compressed
with zlib.

## Test: model 2, `octree_ensemble_check.py`

Setup: extent 2500 × 1000 × 1000, base blocks 5×2×2, σ = 20 on structural and fault
points, 14° on orientations, seed 2026. Each realization is added to the union octree
and, as brute force, to counts on the finest regular grid (`to_regular`). Afterwards both
are compared cell by cell.

| | Level 5, all directions, independent | Level 5, vertical, per formation | Level 6, vertical, per formation |
|---|---|---|---|
| Realizations ok / run | 33 / 40 | 40 / 40 | 10 / 10 |
| Union counts == brute-force counts | yes | yes | yes |
| Mean entropy (bits), union vs. finest | 0.2649 = 0.2649 | 0.1692 = 0.1692 | 0.1543 = 0.1543 |
| Finest grid cells | 655,360 | 655,360 | 5,242,880 |
| Leaves per realization | 128k | 122k | 502k |
| Union cells at the end | 361k (55 %) | 269k (41 %) | 1.43M (27 %) |
| Counts in memory, union vs. finest | 10.1 vs. 13.1 MB | 7.5 vs. 13.1 MB | 40 vs. 105 MB |
| Count update per realization, union vs. finest | 0.11 vs. 0.41 s | 0.09 vs. 0.43 s | 0.41 vs. 3.25 s |
| One realization stored, raw cells / zlib / compact + zlib | 1.8 MB / 292 KB / **17 KB** | 1.7 MB / 273 KB / **10 KB** | 7.0 MB / 1.1 MB / **39 KB** |
| Model run time per realization | 15 s | 14 s | 41 s |

Failures in the first variant: 7 × thin plate spline with fewer than 4 points in a fault
block (as on the regular grid).

## Findings

- **The union octree works and is exact.** It is 1.3–2.6× smaller than counts on the
  finest grid and updates 4–8× faster. The advantage grows with the level: the union
  follows the bands around the surfaces, which grow about 4× per level, while the finest
  grid grows 8× per level. At level 7 the finest counts would be about 840 MB for 5 units.
- **The union stops growing** once the zone where contacts move is covered:
  - level 5, per formation: 269k after 30 realizations, unchanged after 40;
  - level 6: 1.43M after about 7 realizations.

  With independent points it keeps growing slowly, since surfaces get rougher.
- **Storing every realization is cheap with the compact encoding:** 10–17 KB per
  realization at level 5, 39 KB at level 6, so 1000 realizations take 10–40 MB. The raw
  cell list compresses only 6×.
- **Octree realizations are expensive.** 14–15 s at level 5 and 41 s at level 6 on model 2,
  against 0.6 s on the 50×20×20 regular grid of the prototype. 1000 realizations at level 6
  take about 11 h serially, so parallel runs (requirement 4) matter here.
- **Side finding, not octree-specific: GemPy calls on Windows.** Every GemPy computation
  reloads numpy, which registers its DLL folder again. After about 430 GemPy calls in one
  process, imports fail with `WinError 206`. Octree fault models make many GemPy calls, so
  the first runs failed from realization 26 on. The run report found it immediately: one
  group, "FileNotFoundError in compute_fault_domains". The test session already avoids it
  (`tests/conftest.py`, 4af83d6), but scripts and long loops on Windows don't. Linux
  (Docker, CI) is unaffected. The check script applies the same guard.

## Recommendation

- Use the union octree for the counts of a Structural Model Ensemble on an `OctreeGrid`,
  and store every realization in the compact encoding.
- The regular-grid accumulator stays as it is. Both share the statistics (probability,
  entropy, cardinality, most likely unit); for the octree, mean entropy is
  volume-weighted.
- The pre-check that blocks octree ensembles is then no longer needed.
