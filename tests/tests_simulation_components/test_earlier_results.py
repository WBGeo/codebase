"""Initial/boundary values from an earlier simulation (core/simulation_components/earlier_results.py).

Small synthetic meshes, no solver: the earlier "simulation" is a SimulationResults
built from a pyvista grid with analytic nodal values.
"""
import json

import meshio
import numpy as np
import pytest
import pyvista as pv

from core.object_components import MeshResults, MeshType, SimulationResults
from core.simulation_components.earlier_results import (
    EarlierResultsUse, EarlierSimulationValues, FEInterpolator, earlier_values_for_mesh,
    pre_check_mesh_inside_earlier_results, select_time)


def linear(p):
    return 2.0 * p[:, 0] - 3.0 * p[:, 1] + 0.5 * p[:, 2] + 7.0


def trilinear(p):
    # Reproduced exactly by Q1 hexahedra on an axis-aligned grid.
    return 1e-4 * p[:, 0] * p[:, 1] * p[:, 2] + p[:, 0] - p[:, 2]


def curved(p):
    return np.sin(p[:, 0] / 150.0) * np.cos(p[:, 1] / 200.0) + (p[:, 2] / 300.0) ** 2


def box_grid(dims=(6, 5, 4), extent=(0, 1000, 0, 800, 0, 600)):
    x0, x1, y0, y1, z0, z1 = extent
    spacing = ((x1 - x0) / (dims[0] - 1), (y1 - y0) / (dims[1] - 1), (z1 - z0) / (dims[2] - 1))
    grid = pv.ImageData(dimensions=dims, spacing=spacing, origin=(x0, y0, z0)).cast_to_unstructured_grid()
    grid.points = np.asarray(grid.points, dtype=np.float64)   # ImageData gives float32 points
    return grid


def tet_grid(dims=(6, 5, 4), extent=(0, 1000, 0, 800, 0, 600), seed=0):
    """A conforming tetrahedral mesh of the box (Delaunay of slightly jittered
    interior points). ImageData.triangulate() splits every hexahedron on its
    own and can leave neighbouring faces with different diagonals."""
    grid = box_grid(dims, extent)
    pts = np.asarray(grid.points).copy()
    interior = ~np.any(np.isclose(pts, pts.min(0)) | np.isclose(pts, pts.max(0)), axis=1)
    spacing = (pts.max(0) - pts.min(0)) / (np.asarray(dims) - 1)
    pts[interior] += np.random.default_rng(seed).uniform(-0.1, 0.1, (interior.sum(), 3)) * spacing
    return pv.PolyData(pts).delaunay_3d()


def earlier_from_grid(grid, solver="golem", fields=None, times=(0.0, 10.0), frame=None, extra_cells=None):
    """SimulationResults from a pyvista grid; fields: name -> function of points."""
    if fields is None:
        fields = {"pore_pressure": linear, "temperature": curved} if solver == "golem" else {"p": linear, "T": curved}
    cells = np.asarray(grid.cells, dtype=np.int64)
    types = np.asarray(grid.celltypes, dtype=np.int64)
    if extra_cells is not None:            # e.g. 2D elements appended to the mesh
        cells = np.concatenate([cells, extra_cells[0]])
        types = np.concatenate([types, extra_cells[1]])
    pts = np.asarray(grid.points, dtype=float)
    res = SimulationResults(solver=solver)
    for i, t in enumerate(times):
        res.nodes_by_time[t] = pts
        res.cells_by_time[t] = cells
        res.celltypes_by_time[t] = types
        # later time steps scaled, so the time selection is visible
        res.node_data_by_time[t] = {k: f(pts) * (1 + i) for k, f in fields.items()}
    if frame is not None:
        res.mesh_world_to_frame = frame
    return res


def mesh_from_grid(grid, frame=None):
    tets = grid.triangulate()
    conn = np.asarray(tets.cells_dict[pv.CellType.TETRA], dtype=np.int64)
    pts = np.asarray(tets.points, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    sets = {}
    for name, axis, side in (("left", 0, 0), ("right", 0, 1), ("front", 1, 0), ("back", 1, 1),
                             ("bottom", 2, 0), ("top", 2, 1)):
        target = lo[axis] if side == 0 else hi[axis]
        sets[name] = np.flatnonzero(np.isclose(pts[:, axis], target))
    mesh = MeshResults(nodes=pts, elements=[meshio.CellBlock("tetra", conn)], point_sets=sets,
                       mesh_type=MeshType.UNSTRUCTURED)
    if frame is not None:
        mesh.hierarchy_world_to_frame = frame
    return mesh


def rotation_frame(angle_deg, shift):
    """world -> frame: rotate about z, then shift."""
    a = np.radians(angle_deg)
    m = np.eye(4)
    m[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    m[:3, 3] = shift
    return m


def apply(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


# -----------------------------------------------------------------------------
# Exactness
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("element", ["tetra", "hexahedron"])
def test_linear_field_is_reproduced_exactly(element):
    coarse = box_grid()
    if element == "tetra":
        coarse = tet_grid()
    earlier = earlier_from_grid(coarse)
    fine = mesh_from_grid(box_grid((9, 7, 5), (100, 900, 50, 700, 30, 550)))

    values = earlier_values_for_mesh(earlier, fine)

    expected = linear(fine.nodes) * 2          # last time step (factor 2)
    np.testing.assert_allclose(values.values["pressure"], expected, rtol=0, atol=1e-9 * np.ptp(expected))
    assert values.source_time == 10.0 and values.source_solver == "golem"
    assert values.nodes_projected == 0


def test_hexahedra_reproduce_trilinear_fields_and_tets_match_an_own_p1_evaluation():
    grid = box_grid()
    fine = mesh_from_grid(box_grid((9, 7, 5), (100, 900, 50, 700, 30, 550)))
    hexes = earlier_from_grid(grid, fields={"temperature": trilinear, "pore_pressure": curved})
    v = earlier_values_for_mesh(hexes, fine)
    np.testing.assert_allclose(v.values["temperature"], 2 * trilinear(fine.nodes), atol=1e-9)

    tgrid = tet_grid()
    tets = earlier_from_grid(tgrid, fields={"temperature": curved, "pore_pressure": linear})
    v = earlier_values_for_mesh(tets, fine)
    # independent P1 evaluation by brute force over all tets
    pts = np.asarray(tgrid.points)
    conn = np.asarray(tgrid.cells_dict[pv.CellType.TETRA])
    vals = 2 * curved(pts)
    a = pts[conn[:, 0]]
    m = np.stack([pts[conn[:, 1]] - a, pts[conn[:, 2]] - a, pts[conn[:, 3]] - a], axis=2)
    inv = np.linalg.inv(m)
    for i, p in enumerate(np.asarray(fine.nodes)[::7]):
        lam = np.einsum("nij,nj->ni", inv, p - a)
        bary = np.c_[1 - lam.sum(1), lam]
        best = int(np.argmax(bary.min(1)))
        expected = (bary[best] * vals[conn[best]]).sum()
        assert v.values["temperature"][i * 7] == pytest.approx(expected, abs=1e-12)


def test_deformed_hexahedra_reproduce_a_linear_field():
    grid = box_grid((5, 4, 3))
    rng = np.random.default_rng(1)
    pts = np.asarray(grid.points).copy()
    interior = ~np.any(np.isclose(pts, pts.min(0)) | np.isclose(pts, pts.max(0)), axis=1)
    pts[interior] += rng.uniform(-40, 40, size=(interior.sum(), 3))
    grid.points = pts
    earlier = earlier_from_grid(grid)
    fine = mesh_from_grid(box_grid((8, 6, 5), (50, 950, 50, 750, 50, 550)))
    v = earlier_values_for_mesh(earlier, fine)
    np.testing.assert_allclose(v.values["pressure"], 2 * linear(fine.nodes), atol=1e-7)


def test_rotated_and_shifted_frames():
    world_box = (200, 700, 150, 600, 100, 500)
    coarse_frame = rotation_frame(20, (-300, 50, 0))
    fine_frame = rotation_frame(-35, (10, -20, -100))
    # Coarse grid given in its own frame: the world box (0..1000 etc.) mapped into it.
    coarse = tet_grid()
    world_pts = np.asarray(coarse.points).copy()
    coarse.points = apply(coarse_frame, world_pts)
    earlier = earlier_from_grid(coarse, frame=coarse_frame, fields={"pore_pressure": lambda p: linear(apply(np.linalg.inv(coarse_frame), p))})
    fine_grid = box_grid((7, 6, 5), world_box)
    fine_world = np.asarray(fine_grid.points).copy()
    fine_grid.points = apply(fine_frame, fine_world)
    fine = mesh_from_grid(fine_grid, frame=fine_frame)

    v = earlier_values_for_mesh(earlier, fine)

    world_of_fine_nodes = apply(np.linalg.inv(fine_frame), np.asarray(fine.nodes))
    np.testing.assert_allclose(v.values["pressure"], 2 * linear(world_of_fine_nodes), atol=1e-8)


# -----------------------------------------------------------------------------
# Outside, cell types, times, names
# -----------------------------------------------------------------------------

def test_nodes_on_a_shared_face_are_projected_and_nodes_far_outside_are_refused():
    earlier = earlier_from_grid(tet_grid())
    fine_grid = box_grid((7, 6, 5), (500, 1000, 0, 400, 200, 600))   # shares right, front, top
    pts = np.asarray(fine_grid.points).copy()
    pts[np.isclose(pts[:, 0], 1000), 0] += 1e-5                      # slightly outside
    fine_grid.points = pts
    v = earlier_values_for_mesh(earlier, mesh_from_grid(fine_grid))
    # The distance is measured to the clamped point in the element: an upper bound, not the exact projection.
    assert v.nodes_projected == 30 and 1e-5 <= v.max_distance_outside < 3e-5
    # projected onto x = 1000: the value there
    on_face = pts.copy()
    on_face[on_face[:, 0] > 1000, 0] = 1000.0
    np.testing.assert_allclose(v.values["pressure"], 2 * linear(on_face), atol=1e-6)

    pts[pts[:, 0] > 1000, 0] = 1010.0               # clearly outside
    fine_grid.points = pts
    with pytest.raises(ValueError, match="outside the earlier simulation's mesh"):
        earlier_values_for_mesh(earlier, mesh_from_grid(fine_grid))
    with pytest.raises(ValueError, match="outside the earlier simulation's model"):
        pre_check_mesh_inside_earlier_results(mesh_from_grid(fine_grid), earlier)
    pre_check_mesh_inside_earlier_results(mesh_from_grid(box_grid((4, 3, 3), (10, 20, 10, 20, 10, 20))), earlier)
    pre_check_mesh_inside_earlier_results(mesh_from_grid(fine_grid), None)


def test_lower_dimensional_elements_are_ignored_and_quadratic_elements_refused():
    grid = tet_grid()
    tri = np.array([3, 0, 1, 2], dtype=np.int64)
    earlier = earlier_from_grid(grid, extra_cells=(tri, np.array([pv.CellType.TRIANGLE])))
    fine = mesh_from_grid(box_grid((4, 3, 3), (100, 900, 100, 700, 100, 500)))
    v = earlier_values_for_mesh(earlier, fine)
    np.testing.assert_allclose(v.values["pressure"], 2 * linear(fine.nodes), atol=1e-8)

    quad_tet = np.array([10, *range(10)], dtype=np.int64)
    with pytest.raises(ValueError, match="first-order tetrahedra and hexahedra"):
        FEInterpolator(np.zeros((10, 3)), quad_tet, np.array([pv.CellType.QUADRATIC_TETRA]))
    wedge = np.array([6, *range(6)], dtype=np.int64)
    with pytest.raises(ValueError, match="cannot be evaluated"):
        FEInterpolator(np.zeros((6, 3)), wedge, np.array([pv.CellType.WEDGE]))


def test_time_selection_and_solver_variable_names():
    earlier = earlier_from_grid(box_grid(), solver="sfepy", times=(0.0, 5.0, 10.0))
    assert select_time(earlier, None) == 10.0
    assert select_time(earlier, 5.0) == 5.0
    with pytest.raises(ValueError, match="no time step 7"):
        select_time(earlier, 7.0)
    fine = mesh_from_grid(box_grid((4, 3, 3), (100, 900, 100, 700, 100, 500)))
    v = earlier_values_for_mesh(earlier, fine, use="initial_only", time=0.0)
    np.testing.assert_allclose(v.values["pressure"], linear(fine.nodes), atol=1e-8)
    assert set(v.values) == {"pressure", "temperature"}
    assert v.for_initial and not v.for_boundary
    assert set(v.solver_values("golem")) == {"pore_pressure", "temperature"}
    assert set(v.solver_values("sfepy")) == {"p", "T"}

    only_vectors = earlier_from_grid(box_grid(), fields={"velocity": lambda p: np.column_stack([p, p])})
    with pytest.raises(ValueError, match="no scalar values"):
        earlier_values_for_mesh(only_vectors, fine)


def test_values_survive_a_json_round_trip_and_check_the_mesh():
    earlier = earlier_from_grid(box_grid())
    fine = mesh_from_grid(box_grid((4, 3, 3), (100, 900, 100, 700, 100, 500)))
    v = earlier_values_for_mesh(earlier, fine, use=EarlierResultsUse.BOUNDARY_ONLY)
    back = EarlierSimulationValues.model_validate(json.loads(v.model_dump_json()))
    assert back.use == EarlierResultsUse.BOUNDARY_ONLY
    np.testing.assert_array_equal(back.values["temperature"], v.values["temperature"])
    assert back.source() == v.source()
    back.check_mesh(fine)
    with pytest.raises(ValueError, match="Connect the earlier results again"):
        back.check_mesh(mesh_from_grid(box_grid((5, 3, 3), (100, 900, 100, 700, 100, 500))))


def test_simulation_results_keep_frame_and_source_in_json():
    earlier = earlier_from_grid(box_grid(), frame=rotation_frame(30, (1, 2, 3)))
    earlier.earlier_results_source = {"solver": "golem", "time": "10.0"}
    from pydantic import TypeAdapter
    ta = TypeAdapter(SimulationResults)
    back = ta.validate_json(ta.dump_json(earlier))
    np.testing.assert_allclose(back.mesh_world_to_frame, earlier.mesh_world_to_frame)
    assert back.earlier_results_source == {"solver": "golem", "time": "10.0"}


def test_formations_of_the_earlier_simulation_are_stored_and_new_ones_reported(caplog):
    earlier = earlier_from_grid(box_grid())
    earlier.block_names = {1: "Sandstone", 2: "Shale"}
    fine = mesh_from_grid(box_grid((4, 3, 3), (100, 900, 100, 700, 100, 500)))
    v = earlier_values_for_mesh(earlier, fine)
    assert v.source_formations == ["Sandstone", "Shale"]
    back = EarlierSimulationValues.model_validate(json.loads(v.model_dump_json()))
    assert back.source_formations == ["Sandstone", "Shale"]

    with caplog.at_level("WARNING", logger="core.simulation_components.earlier_results"):
        assert v.warn_new_formations(["Sandstone", "Shale"]) == []          # fewer or the same: fine
        assert v.warn_new_formations(["Shale"]) == []
        assert not caplog.records
        assert v.warn_new_formations(["Sandstone", "Salt", "Shale"]) == ["Salt"]
    assert "no formation named 'Salt'" in caplog.text
    assert "initial and boundary values" in caplog.text

    earlier.block_names = {}                                                # results without names: no check
    assert earlier_values_for_mesh(earlier, fine).warn_new_formations(["Salt"]) == []


def test_formations_without_rock_properties_are_reported(caplog):
    from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
        RockUnitProperties, warn_default_rock_properties)
    logger_name = "core.simulation_components.simulation_packages.sfepy.sfepy_model_builder"
    with caplog.at_level("INFO", logger=logger_name):
        assert warn_default_rock_properties(None, ["A", "B"]) == ["A", "B"]
    assert [r.levelname for r in caplog.records] == ["INFO"]
    caplog.clear()
    with caplog.at_level("INFO", logger=logger_name):
        assert warn_default_rock_properties({"A": RockUnitProperties(name="A")}, ["A", "B", "B"]) == ["B"]
        assert warn_default_rock_properties({"A": RockUnitProperties(name="A")}, ["A"]) == []
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "No rock properties for 'B'" in caplog.text


# -----------------------------------------------------------------------------
# Choice of variables
# -----------------------------------------------------------------------------

def _three_field_results(solver="golem"):
    names = {"golem": ("pore_pressure", "temperature"), "sfepy": ("p", "T")}[solver]
    return earlier_from_grid(box_grid(), solver=solver, fields={
        names[0]: linear, names[1]: curved, "disp_x": trilinear,
        "velocity": lambda p: np.column_stack([p[:, 0], p[:, 1], p[:, 2]])})


def test_all_scalar_variables_are_transferred_and_can_be_selected(caplog):
    import logging
    from core.simulation_components.earlier_results import available_variables
    earlier = _three_field_results()
    fine = mesh_from_grid(box_grid((4, 3, 3), (100, 900, 100, 700, 100, 500)))
    assert available_variables(earlier) == ["disp_x", "pore_pressure", "temperature"]

    every = earlier_values_for_mesh(earlier, fine)          # vectors are not transferred
    assert set(every.values) == {"pressure", "temperature", "disp_x"}
    np.testing.assert_allclose(every.values["disp_x"], 2 * trilinear(np.asarray(fine.nodes)), atol=1e-8)
    assert list(every.solver_values("golem")) == ["pore_pressure", "temperature", "disp_x"]
    assert list(every.solver_values("sfepy")) == ["p", "T", "disp_x"]
    with caplog.at_level(logging.INFO):
        assert list(every.generated_problem_values("golem")) == ["pore_pressure", "temperature"]
    assert "not used: disp_x" in caplog.text

    # Solver names and common names select the same variable; order and duplicates do not matter.
    for chosen in (["pore_pressure"], ["pressure"], [" pressure ", "pore_pressure"]):
        assert set(earlier_values_for_mesh(earlier, fine, variables=chosen).values) == {"pressure"}
    assert set(earlier_values_for_mesh(earlier, fine, variables=["disp_x", "temperature"]).values) \
        == {"disp_x", "temperature"}
    assert set(earlier_values_for_mesh(earlier, fine, variables=[]).values) == set(every.values)
    assert set(earlier_values_for_mesh(_three_field_results("sfepy"), fine, variables=["T"]).values) \
        == {"temperature"}

    with pytest.raises(ValueError, match=r"no scalar nodal variable 'porosity'.*available: disp_x, "
                                         r"pore_pressure, temperature \(not scalar: velocity\)"):
        earlier_values_for_mesh(earlier, fine, variables=["porosity"])
    with pytest.raises(ValueError, match="no scalar nodal variable 'velocity'"):
        earlier_values_for_mesh(earlier, fine, variables=["velocity"])


@pytest.mark.parametrize("solver", ["golem", "sfepy"])
def test_selecting_a_per_cell_variable_explains_why_it_is_not_transferred(solver):
    earlier = _three_field_results(solver)
    t = list(earlier.node_data_by_time)[-1]
    earlier.cell_data_by_time = {t: {"vx": np.zeros(len(earlier.cells_by_time[t]))}}
    fine = mesh_from_grid(box_grid((4, 3, 3), (100, 900, 100, 700, 100, 500)))

    with pytest.raises(ValueError, match="Stored per cell: 'vx'. Only values at the nodes") as error:
        earlier_values_for_mesh(earlier, fine, variables=["vx", "porosity"])
    assert "no scalar nodal variable 'vx', 'porosity'" in str(error.value)
    assert ("AuxVariable" in str(error.value)) is (solver == "golem")   # the hint is GOLEM specific

    with pytest.raises(ValueError) as error:                            # unknown everywhere: no such note
        earlier_values_for_mesh(earlier, fine, variables=["porosity"])
    assert "per cell" not in str(error.value)


def test_golem_files_hold_every_transferred_variable(tmp_path):
    from core.simulation_components.earlier_results import write_golem_csv_files
    earlier = _three_field_results()
    fine = mesh_from_grid(box_grid((4, 3, 3), (100, 900, 100, 700, 100, 500)))
    v = earlier_values_for_mesh(earlier, fine)
    names = write_golem_csv_files(fine, v.solver_values("golem"), str(tmp_path), v.use)
    assert sorted(names) == sorted(["IC_pressure.csv", "IC_temperature.csv", "IC_disp_x.csv"]
                                   + [f"BC_{f}.csv" for f in ("left", "right", "front", "back", "bottom", "top")])
    lines = (tmp_path / "BC_top.csv").read_text().splitlines()
    assert lines[0] == "# x,y,z,pore_pressure,temperature,disp_x"     # old columns keep their place
    top = np.loadtxt(tmp_path / "BC_top.csv", delimiter=",")
    np.testing.assert_allclose(top[:, 5], 2 * trilinear(top[:, :3]), atol=1e-8)
    ic = np.loadtxt(tmp_path / "IC_disp_x.csv", delimiter=",")
    assert ic.shape == (len(fine.nodes), 4)


# -----------------------------------------------------------------------------
# Preparing a hierarchical model without running it in WBGeo
# -----------------------------------------------------------------------------

def _rotated_coarse_and_fine():
    coarse_frame = rotation_frame(20, (-300, 50, 0))
    fine_frame = rotation_frame(-35, (10, -20, -100))
    coarse_grid = tet_grid()
    coarse_grid.points = apply(coarse_frame, np.asarray(coarse_grid.points))
    coarse = mesh_from_grid(coarse_grid, frame=coarse_frame)
    fine_grid = box_grid((7, 6, 5), (200, 700, 150, 600, 100, 500))
    fine_grid.points = apply(fine_frame, np.asarray(fine_grid.points))
    fine = mesh_from_grid(fine_grid, frame=fine_frame)
    earlier = earlier_from_grid(coarse_grid, frame=coarse_frame, times=(0.0,), fields={
        "pore_pressure": lambda p: linear(apply(np.linalg.inv(coarse_frame), p))})
    return coarse, fine, earlier, coarse_frame, fine_frame


def test_transfer_points_are_the_fine_nodes_in_the_coarse_frame():
    from core.simulation_components.earlier_results import transfer_points
    coarse, fine, earlier, coarse_frame, fine_frame = _rotated_coarse_and_fine()
    points = transfer_points(coarse, fine)

    nodes = np.asarray(fine.nodes)
    world = apply(np.linalg.inv(fine_frame), nodes)
    every_big, every_small = points["inside_nodes"]["big_frame"], points["inside_nodes"]["small_frame"]
    np.testing.assert_array_equal(every_big[:, 0], np.arange(len(nodes)))
    np.testing.assert_allclose(every_big[:, 1:], apply(coarse_frame, world), atol=1e-9)
    np.testing.assert_allclose(every_small[:, 1:], nodes)
    for face in ("left", "right", "front", "back", "bottom", "top"):
        ids = points["big_frame"][face][:, 0].astype(int)
        np.testing.assert_array_equal(ids, np.unique(fine.point_sets[face]))
        np.testing.assert_allclose(points["small_frame"][face][:, 1:], nodes[ids])
    big_to_small = np.asarray(points["transformation_parameters"]["big_to_small_matrix"])
    np.testing.assert_allclose(apply(big_to_small, every_big[:, 1:]), nodes, atol=1e-9)

    # Sampling the coarse solution at the points gives the builders' values.
    sampled = linear(apply(np.linalg.inv(coarse_frame), every_big[:, 1:]))
    np.testing.assert_allclose(earlier_values_for_mesh(earlier, fine).values["pressure"], sampled, atol=1e-8)

    with pytest.raises(ValueError, match="lie outside the coarse mesh"):
        transfer_points(fine, coarse)


def test_transfer_points_and_values_as_files(tmp_path):
    from core.simulation_components.earlier_results import write_earlier_values_files, write_transfer_points
    coarse, fine, earlier, _, _ = _rotated_coarse_and_fine()
    written = write_transfer_points(coarse, fine, str(tmp_path / "points"))
    assert "big_frame/top_boundary_nodes.csv" in written and "small_frame/inside_nodes.csv" in written
    assert (tmp_path / "points" / "README.txt").is_file()
    top = np.loadtxt(tmp_path / "points" / "big_frame" / "top_boundary_nodes.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(top[:, 1:], transfer_points_rows(coarse, fine, "top"))   # full precision
    params = json.loads((tmp_path / "points" / "transformation_parameters.json").read_text())
    assert set(params) == {"world_to_big_matrix", "world_to_small_matrix", "big_to_small_matrix"}

    names = write_earlier_values_files(earlier, fine, str(tmp_path / "values"), use="boundary_only")
    assert sorted(names) == sorted(f"BC_{f}.csv" for f in ("left", "right", "front", "back", "bottom", "top"))
    bc = np.loadtxt(tmp_path / "values" / "BC_top.csv", delimiter=",")
    expected = earlier_values_for_mesh(earlier, fine).values["pressure"][np.unique(fine.point_sets["top"])]
    np.testing.assert_allclose(bc[:, 3], expected)
    with pytest.raises(ValueError, match="no scalar nodal variable 'temperature'"):
        write_earlier_values_files(earlier, fine, str(tmp_path / "v2"), variables=["temperature"])


def transfer_points_rows(coarse, fine, face):
    from core.simulation_components.earlier_results import transfer_points
    return transfer_points(coarse, fine)["big_frame"][face][:, 1:]


def test_hierarchical_mesh_exporters_accept_the_transfer_points(tmp_path):
    from core.hierarchical_simulation.export_data.vtu.vtu_format import export_meshes_vtu
    from core.simulation_components.earlier_results import transfer_points
    coarse, fine, _, _, _ = _rotated_coarse_and_fine()
    folder = tmp_path / "boundary_nodes"
    export_meshes_vtu(coarse, fine, boundary_nodes=transfer_points(coarse, fine),
                      mesh1_filename=str(tmp_path / "mesh1.vtu"), mesh2_filename=str(tmp_path / "mesh2.vtu"),
                      boundary_folder=str(folder))
    inside = np.loadtxt(folder / "big_frame" / "inside_nodes.csv", delimiter=",", skiprows=1)
    assert len(inside) == len(fine.nodes)
    assert (folder / "small_frame" / "left_boundary_nodes.csv").is_file()
    assert (folder / "transformation_parameters.json").is_file()
