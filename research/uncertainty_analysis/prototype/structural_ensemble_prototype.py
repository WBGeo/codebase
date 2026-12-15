"""
Prototype: uncertainty analysis of a structural model (stage 1 of the design plan).

Synthetic model 2 (one fault, two stratigraphic groups) is computed many times with
randomly perturbed input data, and the ensemble is summarized as unit probability,
information entropy and spaghetti plots.

The script mirrors the planned Workbench design (research/uncertainty_analysis/design_plan.md)
so that each part can later be mapped onto the Workbench. Every part is marked:

  [WORKFLOW]   the user's ordinary workflow, unchanged. In the Workbench: a composed
               workflow (W1), i.e. the normal components collapsed into one box.
  [SETUP]      the uncertainty setup: lists the tagged inputs that actually reach a
               component in this workflow (found by a nominal run with the hook in record
               mode), takes a spread per input (or "fixed"), N and a master seed, and makes
               the sample table. In the Workbench: the Set Up Uncertainty component.
  [LOOP]       runs the workflow once per row of the sample table. In the Workbench: the
               loop (W2), done by the runner. Failed realizations are expected: each run
               goes through the backend function run_realization, which never raises and
               records the failing step, error, cause, traceback, seed and perturbation
               size; RunReport groups the failures. In the Workbench: the runner calls
               the same functions and shows the report.
  [HOOK]       where an input enters a component, the runner calls hook(name, value)
               (backend class TaggedInputHook). It records the tagged values it sees and,
               inside the loop, returns a perturbed copy. In the Workbench: a hook in the
               runner that calls this backend class.
  [ACCUMULATE] each result updates the ensemble statistics and is then dropped, so the
               memory does not grow with N. In the Workbench: accumulator ports (W3).
  [EVALUATE]   plots of the ensemble. In the Workbench: inspectors of the ensemble result.

Nothing in core/ knows about the loop: the components are called exactly as in the
normal model 2 example. Note that the default interpolation parameters are derived from
the data, so they follow the perturbed points in each realization.

Run from the repository root:
    python research/uncertainty_analysis/prototype/structural_ensemble_prototype.py
Figures, the run table, the failure summary and the tracebacks of failed realizations are
written to research/uncertainty_analysis/prototype/output/
(not committed). Runs serially by default; set N_JOBS for parallel runs.
"""

# %% Imports and settings
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.object_components import InputData_FaultElements, InputData_StructuralElements
from core.structural_modeling_components import general, general_faults
from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid
from core.uncertainty_components.ensemble_statistics import StructuralEnsembleAccumulator
from core.uncertainty_components.perturbation import TaggedInputHook
from core.uncertainty_components.run_report import RunReport, run_realization
from core.uncertainty_components.uncertainty_tags import PositionCorrelation, PositionSpread

N_REALIZATIONS = 200       # number of realizations (runs of the workflow)
MASTER_SEED = 2026         # one seed makes the whole ensemble reproducible
N_JOBS = 1                 # parallel processes (1 = serial)
RESOLUTION = (50, 20, 20)  # coarser than the model 2 example (100, 40, 40) to keep it fast

# Spread per input and tagged path; None = keep fixed. Only paths that the nominal run finds
# in the workflow are used.
# - Point positions: PositionSpread with a standard deviation horizontally (X and Y each) and
#   vertically (Z), in model units, and the correlation: INDEPENDENT (every point on its own)
#   or PER_FORMATION (all points of a formation, or of a fault, move together). A plain number
#   = the same in all directions, independent.
# - Orientations: angle in degrees within which 95 % of the perturbed poles lie.
# Examples: PositionSpread(vertical=20) = only Z, typical for borehole picks;
# PositionSpread(vertical=20, correlation=PositionCorrelation.PER_FORMATION) = every surface
# moves up or down as a whole and keeps its shape.
SPREADS = {
    "structural_input": {"surface_points": PositionSpread(horizontal=20.0, vertical=20.0),
                         "orientations": 14.0},
    "fault_input": {"fault_surface_points": PositionSpread(horizontal=20.0, vertical=20.0),
                    "fault_orientations": None},
}

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "output")
DATA = os.path.join("examples", "synthetic_examples", "model2", "input_data", "geological_data")

logging.basicConfig(level=logging.WARNING)


# %% [WORKFLOW] The ordinary model 2 workflow, as in examples/synthetic_examples/model2
def load_inputs():
    """Grid and the two input data objects of model 2 (both read from the same tables)."""
    points = pd.read_csv(os.path.join(DATA, "model2_surface_points_df.csv"))
    orientations = pd.read_csv(os.path.join(DATA, "model2_orientations_df.csv"))
    grid = RegularGrid(extent=(0, 2500, 0, 1000, 0, 1000), resolution=RESOLUTION)
    fault_input = InputData_FaultElements(name="Faults_Model_2", fault_surface_points=points,
                                          fault_orientations=orientations, fault_names=["fault"])
    structural_input = InputData_StructuralElements(
        name="Model_2",
        mapping_object={"Strat_Series2": ("rock4", "rock3"), "Strat_Series1": ("rock2", "rock1")},
        surface_points=points, orientations=orientations)
    return grid, structural_input, fault_input


def no_hook(name, value):
    return value


def workflow(grid, structural_input, fault_input, hook=no_hook):
    """
    Fault model and structural model: the components of the normal workflow, unchanged.

    ``hook(name, value)`` marks where an input enters a component; in the Workbench the
    runner does this for every input of every component, here it is written out. Without
    a hook the workflow is exactly the normal one. A model without faults would simply
    not call the fault components, so the fault input never reaches the hook and its tags
    are never listed.
    """
    fault_frame = general_faults.build_fault_frame(input_data_fault_elements=hook("fault_input", fault_input),
                                                   grid=grid)
    fault_model = general_faults.compute_fault_domains(fault_frame)
    frame = general.build_structural_frame(input_data_elements=hook("structural_input", structural_input),
                                           grid=grid, fault_model_results=fault_model)
    return general.compute_structural_model(frame, extract_meshes=False)


def unit_names(result):
    """Name of each lithology id (0 = basement), from the structural elements."""
    names = {0: "basement"}
    for group in result.structural_frame.structural_groups:
        for element in group.structural_elements:
            if element.id is not None:
                names[element.id] = element.name
    return [names[i] for i in range(max(names) + 1)]


# %% [SETUP] List the tagged inputs, choose spreads, make the sample table
def find_tagged_inputs(grid, structural_input, fault_input):
    """
    Nominal run with the hook in record mode: which tagged values reach a component?
    Returns the nominal result and the list the uncertainty setup shows.
    """
    recorder = TaggedInputHook()
    nominal = workflow(grid, structural_input, fault_input, hook=recorder)
    rows = []
    for name, value in recorder.found_table():
        rows.append({"input": name, "path": value.path, "kind": value.tag.kind.value,
                     "distribution": value.tag.distribution.value, "suggested spread": value.tag.spread,
                     "chosen spread": SPREADS.get(name, {}).get(value.path), "unit": value.tag.unit})
    return nominal, pd.DataFrame(rows)


def check_spreads(found):
    """Spreads for inputs that are not in this workflow are ignored, with a warning."""
    listed = set(zip(found["input"], found["path"]))
    for name, paths in SPREADS.items():
        for path, spread in paths.items():
            if spread is not None and (name, path) not in listed:
                logging.warning("Spread for %s.%s ignored: not part of this workflow.", name, path)


def sample_table(n_realizations, master_seed):
    """One row per realization with its own seed (independent streams from one master seed)."""
    seeds = np.random.SeedSequence(master_seed).generate_state(n_realizations, dtype=np.uint64)
    return pd.DataFrame({"realization": np.arange(n_realizations), "seed": seeds})


# %% [LOOP] + [HOOK] One iteration: perturb the tagged inputs, run the workflow
def run_one(row):
    """
    One realization; never raises. A failed realization is recorded (step, error, cause,
    traceback, size of the perturbation) and the loop continues; failures are expected
    and are left out of the statistics.
    """
    grid, structural_input, fault_input = load_inputs()
    hook = None

    def body(rng):
        nonlocal hook
        # [HOOK] the runner hands the components perturbed copies of the tagged inputs
        hook = TaggedInputHook(SPREADS, rng)
        return workflow(grid, structural_input, fault_input, hook=hook)

    record, result = run_realization(int(row["realization"]), int(row["seed"]), body,
                                     changes=lambda: hook.applied if hook is not None else {})
    lith = None if result is None else np.asarray(result.structural_frame.lith_block)
    return record, lith


def run_loop(table, accumulator, n_jobs=1):
    """[LOOP] Run all realizations, update the accumulator, keep a run report and a convergence record."""
    report, convergence = RunReport(), []
    rows = table.to_dict("records")
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            outcomes = pool.map(run_one, rows)
    else:
        outcomes = map(run_one, rows)
    for record, lith in outcomes:
        if lith is not None:
            accumulator.update(lith)  # [ACCUMULATE] the full result is dropped afterwards
            convergence.append((accumulator.n_realizations, accumulator.mean_entropy()))
        report.add(record)
        if report.n_total % 20 == 0:
            print(f"  {report.n_total}/{len(rows)} realizations ({report.n_failed} failed)")
    return report, pd.DataFrame(convergence, columns=["n", "mean_entropy_bits"])


# %% [EVALUATE] Plots on an x-z section through the middle of the model
def section(block, iy):
    """x-z section (nz, nx) for imshow with z upwards."""
    return np.asarray(block)[:, iy, :].T


def plot_results(accumulator, nominal_lith, names, convergence, grid):
    os.makedirs(OUTPUT, exist_ok=True)
    nx, ny, nz = accumulator.grid_shape
    iy = ny // 2
    x0, x1, _, _, z0, z1 = grid.extent
    extent = (x0, x1, z0, z1)
    cmap = plt.get_cmap("tab10", len(names))

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    im = axes[0, 0].imshow(section(nominal_lith, iy), origin="lower", extent=extent, cmap=cmap,
                           vmin=-0.5, vmax=len(names) - 0.5, aspect="auto")
    axes[0, 0].set_title("Nominal model (unperturbed input data)")
    cbar = fig.colorbar(im, ax=axes[0, 0], ticks=range(len(names)))
    cbar.ax.set_yticklabels(names)

    im = axes[0, 1].imshow(section(accumulator.entropy(), iy), origin="lower", extent=extent,
                           cmap="viridis", aspect="auto")
    axes[0, 1].set_title(f"Information entropy (bits), {accumulator.n_realizations} realizations")
    fig.colorbar(im, ax=axes[0, 1])

    unit = names.index("rock2") if "rock2" in names else 1
    im = axes[1, 0].imshow(section(accumulator.probability(unit), iy), origin="lower", extent=extent,
                           cmap="magma", vmin=0, vmax=1, aspect="auto")
    axes[1, 0].set_title(f"Probability of {names[unit]}")
    fig.colorbar(im, ax=axes[1, 0])

    # Spaghetti plot: the unit boundaries of every kept realization on the section
    ax = axes[1, 1]
    xs = np.linspace(x0, x1, nx)
    zs = np.linspace(z0, z1, nz)
    for block in accumulator.realizations():
        ax.contour(xs, zs, section(block, iy), levels=np.arange(len(names)) + 0.5,
                   colors="k", linewidths=0.3, alpha=0.15)
    medoid = accumulator.realizations()[accumulator.medoid_index()]
    ax.contour(xs, zs, section(medoid, iy), levels=np.arange(len(names)) + 0.5, colors="tab:red",
               linewidths=1.2)
    ax.set_title("Unit boundaries of all realizations (red: medoid realization)")
    ax.set_xlim(x0, x1)
    ax.set_ylim(z0, z1)
    for a in axes.flat:
        a.set_xlabel("x")
        a.set_ylabel("z")
    fig.suptitle(f"Model 2, x-z section at y index {iy}")
    fig.savefig(os.path.join(OUTPUT, "ensemble_sections.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    ax.plot(convergence["n"], convergence["mean_entropy_bits"])
    ax.set_xlabel("number of realizations")
    ax.set_ylabel("mean entropy (bits)")
    ax.set_title("Convergence: mean entropy over the model")
    fig.savefig(os.path.join(OUTPUT, "convergence.png"), dpi=150)
    plt.close("all")


# %% Main
def main():
    grid, structural_input, fault_input = load_inputs()
    nominal, found = find_tagged_inputs(grid, structural_input, fault_input)
    print("[SETUP] Tagged inputs that reach a component in this workflow (nominal run):")
    print(found.to_string(index=False))
    check_spreads(found)

    names = unit_names(nominal)
    table = sample_table(N_REALIZATIONS, MASTER_SEED)

    print(f"\n[LOOP] {N_REALIZATIONS} realizations, {N_JOBS} process(es)")
    accumulator = StructuralEnsembleAccumulator(names, grid_shape=tuple(RESOLUTION), keep_realizations=True)
    start = time.perf_counter()
    report, convergence = run_loop(table, accumulator, n_jobs=N_JOBS)
    elapsed = time.perf_counter() - start

    # Run table (one row per realization), failure summary and tracebacks
    report.save(OUTPUT)
    print(f"\n{elapsed:.0f} s in total ({report.table()['seconds'].mean():.2f} s per realization)")
    print(report.summary_text())
    print(f"Mean entropy: {accumulator.mean_entropy():.3f} bits; "
          f"cells with entropy > 0: {(accumulator.entropy() > 0).mean():.1%}")

    plot_results(accumulator, nominal.structural_frame.lith_block, names, convergence, grid)
    print(f"[EVALUATE] Figures and run table in {OUTPUT}")


if __name__ == "__main__":
    main()
