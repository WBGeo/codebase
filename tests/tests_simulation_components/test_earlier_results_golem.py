"""GOLEM builders with initial/boundary values from an earlier simulation.

The end-to-end test runs the real GOLEM in Docker and is skipped unless the
environment variable WBGEO_GOLEM_TEST_IMAGE names the image, e.g.
registry.git.rwth-aachen.de/wbgeo/container-registry/golem:latest
"""
import logging
import os

import numpy as np
import pytest
from scipy.spatial import cKDTree

from core.simulation_components.earlier_results import EarlierSimulationValues, earlier_values_for_mesh
from core.simulation_components.simulation_packages.golem.golem_model_builder import (
    GolemCustomBuilder, GolemHydrothermalProblemBuilder)
from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid
from core.meshing_components.implicit.export_implicit import create_implicit_structured_mesh

GOLEM_IMAGE = os.environ.get("WBGEO_GOLEM_TEST_IMAGE")


def _values(mesh, use="initial_and_boundary", variables=("pressure", "temperature")):
    z = np.asarray(mesh.nodes)[:, 2]
    fields = {"pressure": 1e6 * (1 - z / 1000.0), "temperature": 60.0 - 0.05 * z}
    return EarlierSimulationValues(use=use, values={k: fields[k] for k in variables},
                                   source_solver="sfepy", source_time=1.0)


def _custom_input(extra=""):
    return f"""[Mesh]
  [m]
    type = FileMeshGenerator
    file = ${{GOLEM_MESH_FILE}}
  []
[]
[Functions]
{extra}
[]
[BCs]
  [p_top]
    type = DirichletBC
    variable = pore_pressure
    boundary = top
    value = 0
  []
[]
[Variables]
  [pore_pressure]
  []
[]
[Kernels]
  [k]
    variable = pore_pressure
  []
[]
[Materials]
  [m]
    block = '1 2 3'
  []
[]
[Executioner]
  type = Transient
[]
[Outputs]
  exodus = true
[]
"""


BC_AND_IC = """  [bc]
    type = GolemFunctionInterpolateInSpace
    file_name = 'files/BC_top.csv'
  []
  [ic]
    type = GolemFunctionInterpolateInSpace
    file_name = 'files/IC_temperature.csv'
  []"""


# -----------------------------------------------------------------------------
# Generated input (fast)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("use, boundary, initial", [
    ("initial_and_boundary", True, True), ("initial_only", False, True), ("boundary_only", True, False)])
def test_generated_input_uses_the_values_as_selected(model1_implicit_mesh, tmp_path,
                                                     use, boundary, initial):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, end_time=1e9,
        earlier_values=_values(model1_implicit_mesh, use=use))
    text = open(builder.build_input_file(str(tmp_path / "wbgeo.i"))).read()
    assert "type = SolutionUserObject" in text and "mesh = 'earlier_values.e'" in text
    assert ("type = FunctionDirichletBC" in text) is boundary
    assert ("[pressure_top]" in text) is not boundary
    assert ("function = earlier_temperature" in text.split("[BCs]")[0]) is initial
    assert ("[initial_temperature]" in text) is not initial
    assert builder.write_auxiliary_files(str(tmp_path)) == ["earlier_values.e"]
    assert (tmp_path / "earlier_values.e").is_file()


def test_generated_input_without_values_is_unchanged(model1_implicit_mesh, tmp_path):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, end_time=1e9)
    text = open(builder.build_input_file(str(tmp_path / "wbgeo.i"))).read()
    assert "earlier" not in text and "[pressure_top]" in text and "[temperature_bottom]" in text
    assert builder.write_auxiliary_files(str(tmp_path)) == []


def test_values_exodus_holds_the_nodal_values(model1_implicit_mesh, tmp_path):
    import netCDF4
    from core.simulation_components.earlier_results import write_values_exodus
    values = _values(model1_implicit_mesh).solver_values("golem")
    path = write_values_exodus(model1_implicit_mesh, values, str(tmp_path / "v.e"))
    with netCDF4.Dataset(path) as ds:
        names = list(netCDF4.chartostring(ds["name_nod_var"][:]))
        assert names == ["pore_pressure", "temperature"]
        coords = np.asarray(ds["coord"][:]).T
        data = ds["vals_nod_var"][0]       # Exodus "normal model": one array for all variables
    _, idx = cKDTree(np.asarray(model1_implicit_mesh.nodes)).query(coords)
    np.testing.assert_allclose(data[1], values["temperature"][idx])


def test_custom_input_and_connected_values_must_agree(model1_implicit_mesh, caplog):
    values = _values(model1_implicit_mesh)
    GolemCustomBuilder(input_file_contents=_custom_input(BC_AND_IC), mesh_results=model1_implicit_mesh,
                       earlier_values=values)
    with pytest.raises(ValueError, match="reads none of"):
        GolemCustomBuilder(input_file_contents=_custom_input(), mesh_results=model1_implicit_mesh,
                           earlier_values=values)
    with pytest.raises(ValueError, match=r"files/BC_top\.csv.*provide only"):
        GolemCustomBuilder(input_file_contents=_custom_input(BC_AND_IC), mesh_results=model1_implicit_mesh,
                           earlier_values=_values(model1_implicit_mesh, use="initial_only"))
    with caplog.at_level(logging.WARNING):
        GolemCustomBuilder(input_file_contents=_custom_input(BC_AND_IC), mesh_results=model1_implicit_mesh,
                           earlier_values=values)
    assert "fixes a value in [BCs]/p_top" in caplog.text


def test_custom_values_need_a_wbgeo_mesh(tmp_path, model1_implicit_mesh):
    mesh_path = tmp_path / "existing.exo"
    mesh_path.write_bytes(b"exo")
    with pytest.raises(ValueError, match="need a WBGeo mesh"):
        GolemCustomBuilder(input_file_contents=_custom_input(BC_AND_IC), mesh_file=str(mesh_path),
                           earlier_values=_values(model1_implicit_mesh))


# -----------------------------------------------------------------------------
# End to end in Docker: faulted model 2, coarse -> finer model around the fault
# -----------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(GOLEM_IMAGE is None, reason="set WBGEO_GOLEM_TEST_IMAGE to run GOLEM in Docker")
def test_faulted_model2_coarse_to_fine_in_golem(model2_implicit_mesh, model2_faulted_structural_result,
                                                build_model2_structural_result, tmp_path):
    from core.simulation_components.simulation_packages.golem.golem_run import run_simulation_golem

    common = dict(end_time=5e9, num_steps=2)
    coarse = run_simulation_golem(
        GolemHydrothermalProblemBuilder(mesh_results=model2_implicit_mesh,
                                        geomodel_result=model2_faulted_structural_result, **common),
        image_name=GOLEM_IMAGE, workspace_dir=str(tmp_path / "coarse"), nproc=2)
    fine_sm = build_model2_structural_result(
        grid=RegularGrid(extent=(700, 1800, 150, 850, 50, 950), resolution=(22, 14, 16)))
    fine_mesh = create_implicit_structured_mesh(geomodel_result=fine_sm)
    values = earlier_values_for_mesh(coarse, fine_mesh)
    fine = run_simulation_golem(
        GolemHydrothermalProblemBuilder(mesh_results=fine_mesh, geomodel_result=fine_sm,
                                        earlier_values=values, **common),
        image_name=GOLEM_IMAGE, workspace_dir=str(tmp_path / "fine"), nproc=2)

    times = sorted(fine.nodes_by_time)
    dist, idx = cKDTree(fine.nodes_by_time[times[-1]]).query(np.asarray(fine_mesh.nodes))
    assert dist.max() < 1e-3
    bnd = values.boundary_node_ids(fine_mesh)
    for var, name in (("pore_pressure", "pressure"), ("temperature", "temperature")):
        want = values.values[name]
        np.testing.assert_allclose(fine.node_data_by_time[times[0]][var][idx], want, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(fine.node_data_by_time[times[-1]][var][idx][bnd], want[bnd],
                                   rtol=1e-10, atol=1e-8)
    assert fine.earlier_results_source["solver"] == "golem"


# -----------------------------------------------------------------------------
# Workbench components (fast)
# -----------------------------------------------------------------------------

def _box_results(extent=(0, 1000, 0, 1000, 0, 1000)):
    """An 'earlier simulation' on a box: linear pressure and temperature."""
    import pyvista as pv
    from core.object_components import SimulationResults
    x0, x1, y0, y1, z0, z1 = extent
    grid = pv.ImageData(dimensions=(5, 4, 6), spacing=((x1 - x0) / 4, (y1 - y0) / 3, (z1 - z0) / 5),
                        origin=(x0, y0, z0)).cast_to_unstructured_grid()
    pts = np.asarray(grid.points, dtype=float)
    res = SimulationResults(solver="golem")
    res.nodes_by_time[1.0] = pts
    res.cells_by_time[1.0] = np.asarray(grid.cells)
    res.celltypes_by_time[1.0] = np.asarray(grid.celltypes)
    res.node_data_by_time[1.0] = {"pore_pressure": 1e6 - 1e3 * pts[:, 2], "temperature": 60 - 0.05 * pts[:, 2]}
    return res


def test_builder_components_pass_the_earlier_values_on(model1_implicit_mesh):
    from core.simulation_components import simulation_workbench_components as wb
    earlier = _box_results()
    golem = wb.build_golem_hydrothermal_problem(model1_implicit_mesh, end_time=1e9,
                                                earlier_results=earlier, earlier_results_use="boundary_only")
    values = golem.inner().earlier_values
    assert values.use == "boundary_only" and values.source_time == 1.0
    z = np.asarray(model1_implicit_mesh.nodes)[:, 2]
    np.testing.assert_allclose(values.values["temperature"], 60 - 0.05 * z, atol=1e-9)

    sfepy = wb.build_hydrothermal_problem(model1_implicit_mesh, earlier_results=earlier)
    assert sfepy.inner().earlier_values.for_initial
    assert wb.build_hydrothermal_problem(model1_implicit_mesh).inner().earlier_values is None


def test_builder_component_refuses_a_mesh_outside_the_earlier_model(model1_implicit_mesh):
    from core.simulation_components import simulation_workbench_components as wb
    small = _box_results(extent=(0, 500, 0, 1000, 0, 1000))
    with pytest.raises(ValueError, match="outside the earlier simulation's model"):
        wb.build_golem_hydrothermal_problem(model1_implicit_mesh, end_time=1e9,
                                            earlier_results=small)


# -----------------------------------------------------------------------------
# Choice of variables; hierarchical models prepared here and run elsewhere
# -----------------------------------------------------------------------------

def test_builder_components_take_only_the_selected_variables(model1_implicit_mesh, tmp_path):
    from core.simulation_components import simulation_workbench_components as wb
    golem = wb.build_golem_hydrothermal_problem(model1_implicit_mesh, end_time=1e9, earlier_results=_box_results(),
                                                earlier_results_variables=["temperature"])
    builder = golem.inner()
    assert set(builder.earlier_values.values) == {"temperature"}
    text = open(builder.build_input_file(str(tmp_path / "wbgeo.i"))).read()
    assert "[pressure_top]" in text and "[temperature_earlier]" in text   # pressure keeps the builder's values
    sfepy = wb.build_hydrothermal_problem(model1_implicit_mesh, earlier_results=_box_results(),
                                          earlier_results_variables=["pore_pressure"])
    assert set(sfepy.inner().earlier_values.values) == {"pressure"}
    with pytest.raises(ValueError, match="no scalar nodal variable 'disp_x'"):
        wb.build_golem_hydrothermal_problem(model1_implicit_mesh, end_time=1e9, earlier_results=_box_results(),
                                            earlier_results_variables=["disp_x"])


def test_custom_input_gets_other_variables_and_generated_input_ignores_them(model1_implicit_mesh, tmp_path):
    import netCDF4
    earlier = _box_results()
    z = earlier.nodes_by_time[1.0][:, 2]
    earlier.node_data_by_time[1.0]["disp_x"] = 1e-3 * z
    values = earlier_values_for_mesh(earlier, model1_implicit_mesh)
    reads_disp = BC_AND_IC.replace("IC_temperature", "IC_disp_x")
    custom = GolemCustomBuilder(input_file_contents=_custom_input(reads_disp), mesh_results=model1_implicit_mesh,
                                earlier_values=values)
    written = custom.write_auxiliary_files(str(tmp_path / "custom"))
    assert "files/IC_disp_x.csv" in written
    ic = np.loadtxt(tmp_path / "custom" / "files" / "IC_disp_x.csv", delimiter=",")
    np.testing.assert_allclose(ic[:, 3], 1e-3 * ic[:, 2], atol=1e-9)

    generated = GolemHydrothermalProblemBuilder(mesh_results=model1_implicit_mesh, end_time=1e9,
                                                earlier_values=values)
    (tmp_path / "generated").mkdir()
    generated.write_auxiliary_files(str(tmp_path / "generated"))
    with netCDF4.Dataset(tmp_path / "generated" / "earlier_values.e") as ds:
        assert list(netCDF4.chartostring(ds["name_nod_var"][:])) == ["pore_pressure", "temperature"]


def test_results_of_a_run_outside_wbgeo_can_be_loaded_and_used(model1_implicit_mesh, tmp_path):
    """Stand-in for a coarse GOLEM run on a cluster: an Exodus file of the WBGeo mesh with nodal values."""
    from core.simulation_components.earlier_results import write_values_exodus
    from core.simulation_components.simulation_packages.golem.golem_run import load_golem_results
    mesh = model1_implicit_mesh.model_copy()
    frame = np.eye(4)
    frame[:3, 3] = (5.0, -7.0, 0.0)                   # a shifted hierarchy frame
    mesh.hierarchy_world_to_frame = frame
    z = np.asarray(mesh.nodes)[:, 2]
    path = write_values_exodus(mesh, {"pore_pressure": 1e6 - 1e3 * z, "temperature": 60 - 0.05 * z},
                               str(tmp_path / "coarse_out.e"))
    (tmp_path / "coarse_out_table.csv").write_text("time,p\n0,1\n1,2\n")

    loaded = load_golem_results(path, mesh)
    assert loaded.solver == "golem"
    np.testing.assert_array_equal(loaded.mesh_world_to_frame, frame)
    assert "coarse_out_table.csv" in loaded.solver_tables
    t = sorted(loaded.node_data_by_time)[-1]
    # VTK's Exodus reader gives the coordinates in single precision.
    np.testing.assert_allclose(loaded.node_data_by_time[t]["temperature"],
                               60 - 0.05 * loaded.nodes_by_time[t][:, 2], rtol=1e-6)

    # A finer model inside it, in the same frame: the values are the coarse solution.
    fine = model1_implicit_mesh.model_copy()
    fine.nodes = 100 + 0.8 * np.asarray(fine.nodes)
    fine.hierarchy_world_to_frame = frame
    values = earlier_values_for_mesh(loaded, fine)
    np.testing.assert_allclose(values.values["temperature"], 60 - 0.05 * np.asarray(fine.nodes)[:, 2], rtol=1e-6)

    with pytest.raises(FileNotFoundError):
        load_golem_results(tmp_path / "missing.e")


def test_workbench_components_for_runs_outside_wbgeo(model1_implicit_mesh, tmp_path):
    import io
    import zipfile
    from core.simulation_components import simulation_workbench_components as wb
    from core.simulation_components.earlier_results import write_values_exodus
    coarse = _box_results(extent=(-100, 1100, -100, 1100, -100, 1100))
    coarse_mesh = model1_implicit_mesh.model_copy()
    coarse_mesh.nodes = np.asarray(coarse.nodes_by_time[1.0])
    coarse_mesh.point_sets = None

    points = wb.export_transfer_points(coarse_mesh, model1_implicit_mesh)
    assert points.filename == "transfer_points.zip"
    names = zipfile.ZipFile(io.BytesIO(points.getvalue())).namelist()
    assert {"README.txt", "transformation_parameters.json", "big_frame/inside_nodes.csv",
            "small_frame/top_boundary_nodes.csv"} <= set(names)
    with pytest.raises(ValueError, match="lie outside the coarse mesh"):
        wb.pre_check_fine_mesh_inside_coarse_mesh(model1_implicit_mesh, coarse_mesh)

    values = wb.export_transferred_values(model1_implicit_mesh, coarse, earlier_results_use="initial_only",
                                          earlier_results_variables=["temperature"])
    assert zipfile.ZipFile(io.BytesIO(values.getvalue())).namelist() == ["IC_temperature.csv"]

    z = np.asarray(model1_implicit_mesh.nodes)[:, 2]
    path = write_values_exodus(model1_implicit_mesh, {"temperature": 60 - 0.05 * z}, str(tmp_path / "out.e"))
    loaded = wb.load_golem_results_from_file(path)                 # absolute paths work as well
    assert loaded.solver == "golem" and loaded.mesh_world_to_frame is None
    with pytest.raises(ValueError, match="not found"):
        wb.load_golem_results_from_file("examples/own_data/does_not_exist.e")
