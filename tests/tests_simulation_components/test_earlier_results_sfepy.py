"""SfePy builders with initial/boundary values from an earlier simulation."""
import json

import numpy as np
import pytest
from pydantic_core import to_jsonable_python
from scipy.spatial import cKDTree

from core.simulation_components.earlier_results import EarlierResultsUse, EarlierSimulationValues, earlier_values_for_mesh
from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
    EARLIER_VALUES_ENV, RockUnitProperties, SfepyCustomBuilder, SfepyHydrothermalProblemBuilder,
    map_mat_id_to_lithology)
from core.simulation_components.simulation_packages.sfepy.sfepy_run import run_simulation_sfepy
from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid
from core.meshing_components.implicit.export_implicit import create_implicit_structured_mesh




def _values_for(mesh, use="initial_and_boundary", variables=("pressure", "temperature")):
    """Analytic stand-in for transferred values (no earlier run needed)."""
    z = np.asarray(mesh.nodes)[:, 2]
    fields = {"pressure": 1e6 * (1 - z / 1000.0), "temperature": 60.0 - 0.05 * z}
    return EarlierSimulationValues(use=use, values={k: fields[k] for k in variables},
                                   source_solver="golem", source_time=1.0)


def _custom_text(mesh, uses_values: bool):
    valid = map_mat_id_to_lithology(mesh)
    lines = "\n".join(f"    'Omega{m}': 'cells of group {m}'," for m in valid)
    text = f"regions = {{\n{lines}\n}}\n"
    if uses_values:
        text = f"import os, numpy as np\n_earlier = np.load(os.environ['{EARLIER_VALUES_ENV}'])\n" + text
    return text


# -----------------------------------------------------------------------------
# Generated input files (fast)
# -----------------------------------------------------------------------------

def test_boundary_and_initial_values_replace_the_builder_settings(model1_implicit_mesh, model1_structural_result, tmp_path):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative", earlier_values=_values_for(model1_implicit_mesh))
    npz = builder.earlier_values.save_npz(str(tmp_path / "e.npz"), model1_implicit_mesh, "sfepy")
    p_text = open(builder.build_pressure_input_file(str(tmp_path / "p.py"), npz)).read()
    t_text = open(builder.build_heat_input_file(str(tmp_path / "t.py"), str(tmp_path / "v.npz"), npz)).read()

    for text in (p_text, t_text):
        assert "'Gamma_Boundary': ('vertex " in text and npz.replace("\\", "\\\\") in text
        compile(text, "generated", "exec")
    assert "'p_earlier': ('Gamma_Boundary', {'p.0': 'earlier_p'})" in p_text and "p_top" not in p_text
    assert "'T_earlier': ('Gamma_Boundary', {'T.0': 'earlier_T'})" in t_text and "'T_top'" not in t_text
    assert "return _earlier_at('T', coor)" in t_text
    boundary = set(map(int, builder.earlier_values.boundary_node_ids(model1_implicit_mesh)))
    sets = model1_implicit_mesh.point_sets
    assert boundary == set().union(*(set(map(int, sets[f])) for f in ("left", "right", "front", "back", "bottom", "top")))


@pytest.mark.parametrize("use, boundary, initial", [
    ("initial_only", False, True), ("boundary_only", True, False)])
def test_only_the_selected_use_changes_the_input_files(model1_implicit_mesh, model1_structural_result, tmp_path,
                                                       use, boundary, initial):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result, linear_solver="iterative",
        earlier_values=_values_for(model1_implicit_mesh, use=use))
    npz = builder.earlier_values.save_npz(str(tmp_path / "e.npz"), model1_implicit_mesh, "sfepy")
    p_text = open(builder.build_pressure_input_file(str(tmp_path / "p.py"), npz)).read()
    t_text = open(builder.build_heat_input_file(str(tmp_path / "t.py"), str(tmp_path / "v.npz"), npz)).read()
    assert ("'p_earlier'" in p_text) is boundary and ("'p_top'" in p_text) is not boundary
    assert ("'T_earlier'" in t_text) is boundary and ("'T_top'" in t_text) is not boundary
    assert ("return _earlier_at('T', coor)" in t_text) is initial


def test_missing_variable_keeps_the_builder_settings(model1_implicit_mesh, model1_structural_result, tmp_path):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result, linear_solver="iterative",
        earlier_values=_values_for(model1_implicit_mesh, variables=("temperature",)))
    npz = builder.earlier_values.save_npz(str(tmp_path / "e.npz"), model1_implicit_mesh, "sfepy")
    p_text = open(builder.build_pressure_input_file(str(tmp_path / "p.py"), npz)).read()
    assert "'p_top'" in p_text and "_earlier" not in p_text


def test_values_for_another_mesh_are_refused(model1_implicit_mesh, model1_structural_result):
    other = EarlierSimulationValues(use="initial_only", values={"temperature": np.zeros(7)})
    with pytest.raises(ValueError, match="Connect the earlier results again"):
        SfepyHydrothermalProblemBuilder(mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
                                        linear_solver="iterative", earlier_values=other)


def test_builder_with_values_survives_a_json_round_trip(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result, linear_solver="iterative",
        earlier_values=_values_for(model1_implicit_mesh, use=EarlierResultsUse.BOUNDARY_ONLY))
    payload = json.loads(json.dumps(to_jsonable_python(builder)))
    back = SfepyHydrothermalProblemBuilder(**payload)
    assert back.earlier_values.use == EarlierResultsUse.BOUNDARY_ONLY
    np.testing.assert_allclose(back.earlier_values.values["temperature"], builder.earlier_values.values["temperature"])


def test_custom_file_and_connected_values_must_agree(model1_implicit_mesh):
    values = _values_for(model1_implicit_mesh)
    SfepyCustomBuilder(input_file_contents=_custom_text(model1_implicit_mesh, True),
                       mesh_results=model1_implicit_mesh, earlier_values=values)
    with pytest.raises(ValueError, match="does not use them"):
        SfepyCustomBuilder(input_file_contents=_custom_text(model1_implicit_mesh, False),
                           mesh_results=model1_implicit_mesh, earlier_values=values)
    with pytest.raises(ValueError, match="no earlier results are connected"):
        SfepyCustomBuilder(input_file_contents=_custom_text(model1_implicit_mesh, True),
                           mesh_results=model1_implicit_mesh)


# -----------------------------------------------------------------------------
# End to end: coarse model -> finer model inside it
# -----------------------------------------------------------------------------

def _match_nodes(result, mesh):
    """Result nodes are renumbered by the reader: index of each mesh node in the result."""
    t = max(result.nodes_by_time)
    dist, idx = cKDTree(result.nodes_by_time[t]).query(np.asarray(mesh.nodes))
    assert dist.max() < 1e-3
    return idx


def _check_fine_run(fine, fine_mesh, values, coarse):
    idx = _match_nodes(fine, fine_mesh)
    times = sorted(fine.nodes_by_time)
    bnd = values.boundary_node_ids(fine_mesh)
    for var, name in (("p", "pressure"), ("T", "temperature")):
        got = fine.node_data_by_time[times[-1]][var][idx]
        np.testing.assert_allclose(got[bnd], values.values[name][bnd], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fine.node_data_by_time[times[0]]["T"][idx], values.values["temperature"], atol=1e-9)
    # The fine temperatures stay within what the coarse model produced
    # (plain Galerkin may overshoot slightly where advection is strong).
    T = fine.node_data_by_time[times[-1]]["T"]
    Tc = coarse.node_data_by_time[max(coarse.node_data_by_time)]["T"]
    margin = 0.02 * np.ptp(Tc)
    assert Tc.min() - margin <= T.min() and T.max() <= Tc.max() + margin
    assert fine.earlier_results_source["use"] == "initial_and_boundary"
    assert fine.earlier_results_source["solver"] == "sfepy"


@pytest.mark.integration
@pytest.mark.slow
def test_model1_coarse_to_fine(model1_implicit_mesh, model1_structural_result):
    from core.structural_modeling_components import general
    common = dict(linear_solver="iterative", end_time=5e9, num_steps=2)
    coarse = run_simulation_sfepy(SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result, **common))
    np.testing.assert_allclose(coarse.mesh_world_to_frame, np.eye(4))

    frame = model1_structural_result.structural_frame.model_copy(deep=True)
    frame.grid = RegularGrid(extent=(200, 800, 250, 750, 150, 850), resolution=(15, 13, 17))
    fine_sm = general.compute_structural_model(frame, extract_meshes=True, verbose=False)
    fine_mesh = create_implicit_structured_mesh(geomodel_result=fine_sm)
    values = earlier_values_for_mesh(coarse, fine_mesh)
    fine = run_simulation_sfepy(SfepyHydrothermalProblemBuilder(
        mesh_results=fine_mesh, geomodel_result=fine_sm, earlier_values=values, **common))
    _check_fine_run(fine, fine_mesh, values, coarse)


@pytest.fixture(scope="module")
def model1_coarse_octree_run(model1_octree_informed_mesh):
    """A coarse SfePy run on the octree-informed mesh of model 1: unlike the
    implicit mesh (which ends at the outermost grid points), it covers the
    whole model extent, so every mesher's mesh of model 1 lies inside it."""
    return run_simulation_sfepy(SfepyHydrothermalProblemBuilder(
        mesh_results=model1_octree_informed_mesh, linear_solver="direct", end_time=5e9, num_steps=2))


def _model1_fine_mesh(kind, request):
    if kind == "implicit":
        return request.getfixturevalue("model1_implicit_mesh")
    sm = request.getfixturevalue("model1_structural_result")
    if kind == "structured":
        from core.meshing_components.explicit.structured.mesh_data import create_structured_mesh_data
        return create_structured_mesh_data(sm, refinement_data=(4, 4, 4))
    if kind == "unstructured":
        from core.meshing_components.explicit.unstructured.mesh_data import create_unstructured_mesh_data
        return create_unstructured_mesh_data(geomodel_result=sm, mesh_size=150, curve_mesh_size=50, tolerance=50)
    from core.meshing_components.implicit.octree_informed import create_octree_informed_structured_mesh
    return create_octree_informed_structured_mesh(
        request.getfixturevalue("model1_octree_structural_result"), n_cells_x=10, n_cells_y=10, n_cells_z=10)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("kind", ["implicit", "structured", "unstructured", "octree_informed"])
def test_every_mesher_takes_values_from_an_earlier_run(kind, model1_coarse_octree_run, request):
    """Smoke test: values from a coarse run on one mesh type reach a fine run
    on each mesher's mesh (hexahedra of all three hexahedral meshers, linear
    tetrahedra plus boundary triangles of the unstructured one)."""
    fine_mesh = _model1_fine_mesh(kind, request)
    values = earlier_values_for_mesh(model1_coarse_octree_run, fine_mesh)
    fine = run_simulation_sfepy(SfepyHydrothermalProblemBuilder(
        mesh_results=fine_mesh, earlier_values=values, linear_solver="direct", end_time=5e9, num_steps=2))
    _check_fine_run(fine, fine_mesh, values, model1_coarse_octree_run)


@pytest.mark.integration
@pytest.mark.slow
def test_faulted_model2_coarse_to_fine_with_fault_zone(model2_zone_implicit_mesh, build_model2_structural_result):
    """A finer model around the fault: the fault's damage zone is a separate,
    more permeable rock unit in both models."""
    # 10x the rock: at 100x, plain Galerkin oscillates already in the coarse model.
    zone = RockUnitProperties(name="fault_damage_zone", permeability=1e-13)
    common = dict(linear_solver="direct", end_time=5e9, num_steps=2, rock_properties={"fault_damage_zone": zone})
    coarse = run_simulation_sfepy(SfepyHydrothermalProblemBuilder(mesh_results=model2_zone_implicit_mesh, **common))

    fine_sm = build_model2_structural_result(
        damage_zone_margin=100.0,
        grid=RegularGrid(extent=(700, 1800, 150, 850, 50, 950), resolution=(22, 14, 16)))
    fine_mesh = create_implicit_structured_mesh(geomodel_result=fine_sm)
    values = earlier_values_for_mesh(coarse, fine_mesh)
    fine = run_simulation_sfepy(SfepyHydrothermalProblemBuilder(mesh_results=fine_mesh, earlier_values=values, **common))
    _check_fine_run(fine, fine_mesh, values, coarse)
    assert "fault_damage_zone" in fine.block_names.values()
    # The fine model sees the same fault as the coarse one: its pressure stays close.
    idx = _match_nodes(fine, fine_mesh)
    t = max(fine.nodes_by_time)
    p = fine.node_data_by_time[t]["p"][idx]
    assert np.abs(p - values.values["pressure"]).mean() < 0.05 * np.ptp(values.values["pressure"])


@pytest.mark.integration
@pytest.mark.slow
def test_custom_sfepy_file_reads_the_values(model1_implicit_mesh, model1_structural_result, tmp_path):
    """A custom file fixes T on all faces from the values file and solves steady conduction."""
    values = _values_for(model1_implicit_mesh, use="boundary_only", variables=("temperature",))
    text = f'''
import os
import numpy as np
from scipy.spatial import cKDTree

filename_mesh = os.environ.get("TEMP_MESH_FILE", "filename.mesh")
_earlier = np.load(os.environ["{EARLIER_VALUES_ENV}"])
_ids = np.unique(np.concatenate([_earlier["face_" + f] for f in ("left", "right", "front", "back", "bottom", "top")]))
_tree = cKDTree(_earlier["coors"])

regions = {{
    'Omega': 'all',
{chr(10).join(f"    'Omega{m}': 'cells of group {m}'," for m in map_mat_id_to_lithology(model1_implicit_mesh))}
    'Gamma': ('vertex ' + ','.join(map(str, _ids)), 'vertex'),
}}
fields = {{'temperature': ('real', 1, 'Omega', 1)}}
variables = {{'T': ('unknown field', 'temperature', 0), 's': ('test field', 'temperature', 'T')}}
materials = {{'m': ({{'k': 2.0}},)}}

def get_T(ts, coors, **kwargs):
    return _earlier['T'][_tree.query(coors)[1]]

functions = {{'get_T': (get_T,)}}
ebcs = {{'fix': ('Gamma', {{'T.0': 'get_T'}})}}
integrals = {{'i': 2}}
equations = {{'heat': 'dw_laplace.i.Omega(m.k, s, T) = 0'}}
# A (quasi-static) time solver: the result reader picks up numbered output files only.
solvers = {{
    'ls': ('ls.scipy_direct', {{}}),
    'newton': ('nls.newton', {{'i_max': 1, 'eps_a': 1e-10}}),
    'ts': ('ts.simple', {{'t0': 0.0, 't1': 1.0, 'n_step': 2, 'quasistatic': True}}),
}}
options = {{'nls': 'newton', 'ls': 'ls', 'ts': 'ts', 'save_times': 'all',
           'output_dir': os.environ.get('SFEpy_OUTPUT_DIR', '.')}}
'''
    builder = SfepyCustomBuilder(input_file_contents=text, mesh_results=model1_implicit_mesh,
                                 geomodel_result=model1_structural_result, earlier_values=values)
    result = run_simulation_sfepy(builder)
    idx = _match_nodes(result, model1_implicit_mesh)
    T = result.node_data_by_time[max(result.node_data_by_time)]["T"][idx]
    # Linear boundary values, constant conductivity: the solution is the same linear field.
    np.testing.assert_allclose(T, values.values["temperature"], atol=1e-6)
    assert result.earlier_results_source["use"] == "boundary_only"
