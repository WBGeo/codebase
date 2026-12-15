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
  [ACCUMULATE] each result is added to the Structural Model Ensemble (backend type, design
               plan 2.6) and is then dropped, so the memory does not grow with the size of
               the results. In the Workbench: the ensemble is the value on the carry port (W3).
  [EVALUATE]   plots of the ensemble. In the Workbench: inspectors of the ensemble result.

Nothing in core/ knows about the loop: the components are called exactly as in the
normal model 2 example. Note that the default interpolation parameters are derived from
the data, so they follow the perturbed points in each realization.

Run from the repository root:
    python research/uncertainty_analysis/prototype/structural_ensemble_prototype.py [--realizations 100]
Then look at the result plot by plot (interactive windows, from the saved ensemble):
    python research/uncertainty_analysis/prototype/show_ensemble.py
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
from core.uncertainty_components import ensemble_surfaces
from core.uncertainty_components import ensemble_visualization as viz
from core.uncertainty_components.ensemble_types import EnsembleInput, EnsembleSetup, StructuralModelEnsemble
from core.uncertainty_components.ensemble_visualization import EnsembleView
from core.uncertainty_components.perturbation import TaggedInputHook
from core.uncertainty_components.run_report import run_realization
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
    # Faults move as a whole (one shift per fault): with every fault point moving on its own, the fault
    # of model 2 closed into a bowl in 38 of 90 realizations instead of cutting through the model.
    "fault_input": {"fault_surface_points": PositionSpread(horizontal=20.0, vertical=20.0,
                                                          correlation=PositionCorrelation.PER_FORMATION),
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
    # surface meshes: the ensemble keeps each realization's surfaces for smooth boundary lines
    return general.compute_structural_model(frame, extract_meshes=True)


# %% [SETUP] List the tagged inputs, choose spreads, make the sample table
def find_tagged_inputs(grid, structural_input, fault_input):
    """
    Nominal run with the hook in record mode: which tagged values reach a component?
    Returns the nominal result, the list the uncertainty setup shows, and the same list
    for the ensemble's setup record.
    """
    recorder = TaggedInputHook()
    nominal = workflow(grid, structural_input, fault_input, hook=recorder)
    rows, inputs = [], []
    for name, value in recorder.found_table():
        chosen = SPREADS.get(name, {}).get(value.path)
        rows.append({"input": name, "path": value.path, "kind": value.tag.kind.value,
                     "distribution": value.tag.distribution.value, "suggested spread": value.tag.spread,
                     "chosen spread": chosen, "unit": value.tag.unit})
        inputs.append(EnsembleInput(input=name, path=value.path, kind=value.tag.kind, spread=chosen,
                                    distribution=value.tag.distribution, unit=value.tag.unit))
    return nominal, pd.DataFrame(rows), inputs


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
    if result is None:
        return record, None, None, None
    # Only what the ensemble needs goes back (a whole structural model is ~30 MB): lithology and surfaces.
    surfaces = ensemble_surfaces.surface_meshes(result, ensemble_surfaces.surface_list(result))
    return record, np.asarray(result.structural_frame.lith_block), result.structural_frame.cells, surfaces


def run_loop(table, ensemble, n_jobs=1):
    """[LOOP] Run all realizations and add each one to the ensemble (failed runs are only recorded)."""
    rows = table.to_dict("records")
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            outcomes = pool.map(run_one, rows)
    else:
        outcomes = map(run_one, rows)
    for done, (record, lith, cells, surfaces) in enumerate(outcomes, start=1):
        if lith is None:
            ensemble.add_failed(record)
        else:
            ensemble.add_lithology(record, lith, cells, surface_meshes=surfaces)  # [ACCUMULATE] the full result is dropped afterwards
        if done % 20 == 0:
            print(f"  {done}/{len(rows)} realizations ({ensemble.run.n_failed} failed)")


# %% [EVALUATE] The future inspectors (core/uncertainty_components/ensemble_visualization.py)
def plot_results(ensemble):
    """Every plot comes from the ensemble object alone; figures go to OUTPUT."""
    os.makedirs(OUTPUT, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    for ax, view in zip(axes.flat, [EnsembleView.NOMINAL, EnsembleView.ENTROPY, EnsembleView.PROBABILITY,
                                    EnsembleView.MOST_LIKELY_UNIT]):
        viz.plot_ensemble_2D(ensemble, view, unit="rock2", axis="y", ax=ax, show=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT, "ensemble_sections.png"), dpi=130)
    fig, _ = viz.plot_unit_boundaries_2D(ensemble, axis="y", show=False)
    fig.savefig(os.path.join(OUTPUT, "unit_boundaries.png"), dpi=130)
    viz.plot_convergence_and_volumes(ensemble, show=False).savefig(os.path.join(OUTPUT, "convergence_volumes.png"),
                                                                   dpi=130)
    for view in (EnsembleView.ENTROPY, EnsembleView.PROBABILITY):
        plotter = viz.plot_ensemble_3D(ensemble, view, unit="rock2", off_screen=True, show=False)
        plotter.screenshot(os.path.join(OUTPUT, f"ensemble_3D_{view.name.lower()}.png"))
        plotter.close()
    plt.close("all")
    with open(os.path.join(OUTPUT, "detailed_report.txt"), "w", encoding="utf-8") as file:
        file.write(viz.detailed_report(ensemble))


# %% Main
def main(n_realizations=N_REALIZATIONS):
    grid, structural_input, fault_input = load_inputs()
    nominal, found, inputs = find_tagged_inputs(grid, structural_input, fault_input)
    print("[SETUP] Tagged inputs that reach a component in this workflow (nominal run):")
    print(found.to_string(index=False))
    check_spreads(found)

    table = sample_table(n_realizations, MASTER_SEED)
    setup = EnsembleSetup(inputs=inputs, n_realizations=n_realizations, master_seed=MASTER_SEED,
                          workflow_steps=["Build Fault Frame", "Compute Fault Model", "Build Structural Frame",
                                          "Compute Structural Model"])
    ensemble = StructuralModelEnsemble.start(setup, nominal)

    print(f"\n[LOOP] {n_realizations} realizations, {N_JOBS} process(es)")
    start = time.perf_counter()
    run_loop(table, ensemble, n_jobs=N_JOBS)
    elapsed = time.perf_counter() - start

    # Run table (one row per realization), failure summary and tracebacks; the ensemble as JSON
    ensemble.run.report().save(OUTPUT)
    json_path = os.path.join(OUTPUT, "structural_model_ensemble.json")
    with open(json_path, "w", encoding="utf-8") as file:
        file.write(ensemble.model_dump_json())
    print(f"\n{elapsed:.0f} s in total ({ensemble.run.report().table()['seconds'].mean():.2f} s per realization)")
    print(ensemble.summary_text())
    print(f"Cells with entropy > 0: {(ensemble.entropy() > 0).mean():.1%}; ensemble as JSON: "
          f"{os.path.getsize(json_path) / 1e6:.1f} MB")

    plot_results(ensemble)
    print(f"[EVALUATE] Figures, run table and ensemble in {OUTPUT}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Uncertainty analysis prototype on synthetic model 2.")
    parser.add_argument("--realizations", type=int, default=N_REALIZATIONS,
                        help=f"number of realizations (default {N_REALIZATIONS})")
    main(parser.parse_args().realizations)
