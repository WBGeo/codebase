"""
Octree ensembles: union octree vs. the finest regular grid (investigation, stage 2).

Runs model 2 on an OctreeGrid with perturbed input data and adds every realization
to both
- a ``UnionOctreeCounts`` (counts on the union of the realizations' octrees), and
- brute-force counts on the finest equivalent regular grid (``to_regular``),
then checks that both agree cell by cell and compares size and time. Also measures
how well an octree realization (leaves + lithology) compresses.

Run from the repository root:
    python research/uncertainty_analysis/octree_investigation/octree_ensemble_check.py N VARIANT OUT_DIR [MAX_LEVEL]
VARIANT: iso_ind (20 m in all directions, independent) or z_pf (20 m vertical, per formation).
"""

import json
import logging
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
logging.disable(logging.WARNING)

# Windows only: every GemPy computation reloads numpy, which registers its DLL folder again;
# after ~430 GemPy calls in one process imports fail with WinError 206. The test session
# avoids this in tests/conftest.py; this long loop needs the same guard (see the report).
if hasattr(os, "add_dll_directory"):
    _add_dll_directory, _handles = os.add_dll_directory, {}

    def _add_once(path):
        key = os.path.normcase(os.path.abspath(os.fspath(path)))
        if key not in _handles:
            _handles[key] = _add_dll_directory(path)
        return _handles[key]

    os.add_dll_directory = _add_once

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.object_components import InputData_FaultElements, InputData_StructuralElements
from core.structural_modeling_components import general, general_faults
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid, to_regular
from core.uncertainty_components.perturbation import TaggedInputHook
from core.uncertainty_components.run_report import RunReport, run_realization
from core.uncertainty_components.uncertainty_tags import PositionCorrelation, PositionSpread
from research.uncertainty_analysis.octree_investigation.union_octree_counts import UnionOctreeCounts, leaf_intervals

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "iso_ind"
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "output", VARIANT)
DATA = os.path.join("examples", "synthetic_examples", "model2", "input_data", "geological_data")
MAX_LEVEL = int(sys.argv[4]) if len(sys.argv) > 4 else 5
GRID = OctreeGrid(extent=(0, 2500, 0, 1000, 0, 1000), base_resolution=(5, 2, 2), max_level=MAX_LEVEL)

POSITION = {
    "iso_ind": PositionSpread(horizontal=20.0, vertical=20.0),
    "z_pf": PositionSpread(vertical=20.0, correlation=PositionCorrelation.PER_FORMATION),
}[VARIANT]
SPREADS = {"structural_input": {"surface_points": POSITION, "orientations": 14.0},
           "fault_input": {"fault_surface_points": POSITION}}


def load_inputs():
    points = pd.read_csv(os.path.join(DATA, "model2_surface_points_df.csv"))
    orientations = pd.read_csv(os.path.join(DATA, "model2_orientations_df.csv"))
    fault_input = InputData_FaultElements(name="Faults_Model_2", fault_surface_points=points,
                                          fault_orientations=orientations, fault_names=["fault"])
    structural_input = InputData_StructuralElements(
        name="Model_2",
        mapping_object={"Strat_Series2": ("rock4", "rock3"), "Strat_Series1": ("rock2", "rock1")},
        surface_points=points, orientations=orientations)
    return structural_input, fault_input


def workflow(structural_input, fault_input, hook):
    fault_frame = general_faults.build_fault_frame(input_data_fault_elements=hook("fault_input", fault_input),
                                                   grid=GRID)
    fault_model = general_faults.compute_fault_domains(fault_frame)
    frame = general.build_structural_frame(input_data_elements=hook("structural_input", structural_input),
                                           grid=GRID, fault_model_results=fault_model)
    return general.compute_structural_model(frame, extract_meshes=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    structural_input, fault_input = load_inputs()
    seeds = np.random.SeedSequence(2026).generate_state(N, dtype=np.uint64)
    n_units = 5  # basement + rock1..rock4
    union = UnionOctreeCounts(GRID, ["basement", "rock1", "rock2", "rock3", "rock4"])
    finest = np.zeros((int(np.prod(GRID.finest_resolution)), n_units), dtype=np.int32)
    report, rows = RunReport(), []
    for i, seed in enumerate(seeds):
        hook = None

        def body(rng):
            nonlocal hook
            hook = TaggedInputHook(SPREADS, rng)
            return workflow(structural_input, fault_input, hook)

        record, result = run_realization(i, int(seed), body, changes=lambda: hook.applied if hook else {})
        report.add(record)
        if result is None:
            continue
        cells = result.structural_frame.cells
        lith = np.asarray(result.structural_frame.lith_block)
        t0 = time.perf_counter()
        union.update(cells, lith)
        t_union = time.perf_counter() - t0
        t0 = time.perf_counter()
        expanded = to_regular(GRID, cells, lith).reshape(-1)
        finest[np.arange(finest.shape[0]), expanded] += 1
        t_finest = time.perf_counter() - t0
        member = (cells.level.tobytes() + cells.ijk.astype(np.int32).tobytes()
                  + lith.astype(np.uint8).tobytes())
        # Compact form: leaves sorted along the Morton curve; the levels alone define the
        # tiling (each start = sum of the previous lengths), so store level + lithology only.
        starts, _ = leaf_intervals(GRID, cells)
        order = np.argsort(starts)
        compact = cells.level[order].astype(np.uint8).tobytes() + lith[order].astype(np.uint8).tobytes()
        rows.append({"realization": i, "model_s": record.seconds, "leaves": len(cells),
                     "union_cells": len(union.starts), "union_update_ms": 1e3 * t_union,
                     "finest_update_ms": 1e3 * t_finest, "member_raw_kb": len(member) / 1e3,
                     "member_zlib_kb": len(zlib.compress(member, 6)) / 1e3,
                     "member_compact_zlib_kb": len(zlib.compress(compact, 6)) / 1e3})
        print(f"{i}: leaves {len(cells)}, union {len(union.starts)}, "
              f"union {1e3 * t_union:.0f} ms, finest {1e3 * t_finest:.0f} ms", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "per_realization.csv"), index=False)
    report.save(OUT)

    # Exactness: union counts expanded onto the finest grid == brute-force counts
    union_cells = union.cells()
    index = to_regular(GRID, union_cells, np.arange(len(union_cells))).reshape(-1)
    exact = bool(np.array_equal(union.counts[index], finest))
    p = finest / union.n_realizations
    with np.errstate(divide="ignore", invalid="ignore"):
        h_finest = np.where(p > 0, -p * np.log2(p), 0.0).sum(axis=1)
    summary = {
        "variant": VARIANT, "n": N, "max_level": MAX_LEVEL, "ok": report.n_ok, "failed": report.n_failed,
        "exact_match": exact,
        "mean_entropy_union_volume_weighted": union.mean_entropy(),
        "mean_entropy_finest": float(h_finest.mean()),
        "finest_cells": int(finest.shape[0]),
        "union_cells_final": int(len(union.starts)),
        "union_counts_mb": union.counts.nbytes / 1e6 + union.starts.nbytes / 1e6,
        "finest_counts_mb": finest.nbytes / 1e6,
        "mean_leaves_per_realization": float(table["leaves"].mean()),
        "mean_model_s": float(table["model_s"].mean()),
        "mean_union_update_ms": float(table["union_update_ms"].mean()),
        "mean_finest_update_ms": float(table["finest_update_ms"].mean()),
        "mean_member_raw_kb": float(table["member_raw_kb"].mean()),
        "mean_member_zlib_kb": float(table["member_zlib_kb"].mean()),
        "mean_member_compact_zlib_kb": float(table["member_compact_zlib_kb"].mean()),
    }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(report.summary_text())

    # Entropy section (y middle) from the union octree, and union cell size
    nx, ny, nz = GRID.finest_resolution
    h = to_regular(GRID, union_cells, union.entropy()).reshape(nx, ny, nz)[:, ny // 2, :].T
    lvl = to_regular(GRID, union_cells, union_cells.level.astype(float)).reshape(nx, ny, nz)[:, ny // 2, :].T
    x0, x1, _, _, z0, z1 = GRID.extent
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    im = axes[0].imshow(h, origin="lower", extent=(x0, x1, z0, z1), cmap="viridis", aspect="auto")
    axes[0].set_title(f"Entropy (bits) on the union octree, {union.n_realizations} realizations ({VARIANT})")
    fig.colorbar(im, ax=axes[0])
    im = axes[1].imshow(lvl, origin="lower", extent=(x0, x1, z0, z1), cmap="magma", aspect="auto")
    axes[1].set_title("Level of the union octree cells")
    fig.colorbar(im, ax=axes[1])
    fig.savefig(os.path.join(OUT, "union_entropy_section.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    ax.plot(table.index + 1, table["union_cells"], label="union octree cells")
    ax.plot(table.index + 1, table["leaves"], label="leaves of the realization")
    ax.axhline(finest.shape[0], color="k", ls="--", label="finest regular grid")
    ax.set_yscale("log")
    ax.set_xlabel("realizations added")
    ax.legend()
    fig.savefig(os.path.join(OUT, "union_growth.png"), dpi=130)


if __name__ == "__main__":
    main()
