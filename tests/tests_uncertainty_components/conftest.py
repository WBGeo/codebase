"""Small Structural Model Ensembles of synthetic model 2 on both grid types, shared by the ensemble tests."""

import os

import numpy as np
import pandas as pd
import pytest

from core.object_components import InputData_FaultElements, InputData_StructuralElements
from core.structural_modeling_components import general, general_faults
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid, RegularGrid
from core.uncertainty_components.ensemble_types import EnsembleInput, EnsembleSetup, StructuralModelEnsemble
from core.uncertainty_components.perturbation import TaggedInputHook
from core.uncertainty_components.run_report import OK, run_realization
from core.uncertainty_components.uncertainty_tags import PositionCorrelation, PositionSpread, UncertaintyKind

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO_ROOT, "examples", "synthetic_examples", "model2", "input_data", "geological_data")
SPREAD = PositionSpread(vertical=20.0, correlation=PositionCorrelation.PER_FORMATION)
SPREADS = {"structural_input": {"surface_points": SPREAD}}
#: Successful realizations in each ensemble (plus one failed run).
N = 3


def _inputs():
    points = pd.read_csv(os.path.join(DATA, "model2_surface_points_df.csv"))
    orientations = pd.read_csv(os.path.join(DATA, "model2_orientations_df.csv"))
    faults = InputData_FaultElements(name="f", fault_surface_points=points, fault_orientations=orientations,
                                     fault_names=["fault"])
    structure = InputData_StructuralElements(
        name="m", mapping_object={"Strat_Series2": ("rock4", "rock3"), "Strat_Series1": ("rock2", "rock1")},
        surface_points=points, orientations=orientations)
    return structure, faults


def _workflow(grid, structure, faults, hook):
    fault_model = general_faults.compute_fault_domains(
        general_faults.build_fault_frame(input_data_fault_elements=faults, grid=grid))
    frame = general.build_structural_frame(input_data_elements=hook("structural_input", structure), grid=grid,
                                           fault_model_results=fault_model)
    return general.compute_structural_model(frame, extract_meshes=True)


def _setup():
    return EnsembleSetup(inputs=[EnsembleInput(input="structural_input", path="surface_points",
                                               kind=UncertaintyKind.POINT_POSITIONS, spread=SPREAD,
                                               unit="model units"),
                                 EnsembleInput(input="structural_input", path="orientations",
                                               kind=UncertaintyKind.ORIENTATIONS)],
                         n_realizations=N, master_seed=7, workflow_steps=["Compute Fault Model",
                                                                          "Compute Structural Model"])


def _ensemble(grid):
    """An ensemble of N realizations plus one failed run; also returns the realizations' results."""
    structure, faults = _inputs()
    nominal = _workflow(grid, structure, faults, lambda name, value: value)
    ensemble = StructuralModelEnsemble.start(_setup(), nominal)
    results = []
    for i, seed in enumerate(np.random.SeedSequence(7).generate_state(N, dtype=np.uint64)):
        record, result = run_realization(i, int(seed), lambda rng: _workflow(grid, structure, faults,
                                                                             TaggedInputHook(SPREADS, rng)))
        assert record.status == OK
        ensemble.add_realization(record, result)
        results.append(result)
    failed, _ = run_realization(N, 1, lambda rng: general.compute_structural_model(None))
    ensemble.add_failed(failed)
    return ensemble, results


@pytest.fixture(scope="session")
def regular():
    """(ensemble, results) on a Regular Grid 10 x 6 x 5."""
    return _ensemble(RegularGrid(extent=(0, 2500, 0, 1000, 0, 1000), resolution=(10, 6, 5)))


@pytest.fixture(scope="session")
def octree():
    """(ensemble, results) on an Octree Grid, max level 2."""
    return _ensemble(OctreeGrid(extent=(0, 2500, 0, 1000, 0, 1000), base_resolution=(5, 2, 2), max_level=2))
