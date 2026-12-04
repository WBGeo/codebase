"""
Fault damage zones in the structural model (damage_zones.py), on a regular grid.

Faults and layers are generated analytically (planar faults, horizontal
surfaces); the expected zone cells follow from the exact distance to the fault
plane. Cells whose distance lies close to the margin are left out of the
comparison, since the fault surface is a marching-cubes mesh of the
interpolated fault.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import core.structural_modeling_components.general as general
import core.structural_modeling_components.general_faults as general_faults
from core.object_components import InputData_FaultElements, InputData_StructuralElements
from core.structural_modeling_components.damage_zones import lithology_group_index
from core.structural_modeling_components.structural_objects.grids.grid_classes import (
    OctreeGrid, RegularGrid, to_regular)

# Asymmetric resolution to catch axis-order bugs; cell centres at x = 0.025 + 0.05 k.
GRID = dict(extent=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), resolution=(20, 6, 15))
YS = np.linspace(0.05, 0.95, 5)


def _plane_fault(name: str, point, normal) -> tuple[list[dict], list[dict]]:
    """Surface points and orientations of a planar fault through ``point`` with ``normal``."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.cross(normal, [0.0, 1.0, 0.0])
    if np.linalg.norm(u) < 1e-9:
        u = np.array([1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    sp, ori = [], []
    for a in np.linspace(-0.45, 0.45, 7):
        for b in np.linspace(-0.45, 0.45, 5):
            p = np.asarray(point, float) + a * u + b * v
            sp.append({"X": p[0], "Y": p[1], "Z": p[2], "formation": name})
            ori.append({"X": p[0], "Y": p[1], "Z": p[2], "G_x": normal[0], "G_y": normal[1], "G_z": normal[2],
                        "formation": name})
    return sp, ori


def _layers(groups: dict[str, tuple[tuple[str, float], ...]]) -> InputData_StructuralElements:
    """Horizontal surfaces across the whole model: {group: ((formation, z), ...)}, youngest first."""
    sp, ori = [], []
    for surfaces in groups.values():
        for name, z in surfaces:
            for x in np.linspace(0.05, 0.95, 6):
                for y in YS:
                    sp.append({"X": x, "Y": y, "Z": z, "formation": name})
                    ori.append({"X": x, "Y": y, "Z": z, "G_x": 0.0, "G_y": 0.0, "G_z": 1.0, "formation": name})
    return InputData_StructuralElements(
        name="layers", mapping_object={g: tuple(n for n, _ in s) for g, s in groups.items()},
        surface_points=pd.DataFrame(sp), orientations=pd.DataFrame(ori))


def _frame(groups, faults: dict[str, tuple], grid=None):
    grid = RegularGrid(**GRID) if grid is None else grid
    sp, ori = [], []
    for name, (point, normal) in faults.items():
        s, o = _plane_fault(name, point, normal)
        sp += s
        ori += o
    data_faults = InputData_FaultElements(name="faults", fault_names=list(faults),
                                          fault_surface_points=pd.DataFrame(sp), fault_orientations=pd.DataFrame(ori))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fault_model = general_faults.compute_fault_domains(
            general_faults.build_fault_frame(input_data_fault_elements=data_faults, grid=grid))
        return general.build_structural_frame(input_data_elements=_layers(groups), grid=grid,
                                              fault_model_results=fault_model)


def _compute(frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return general.compute_structural_model(frame, verbose=False).structural_frame


def _distance_to_plane(grid: RegularGrid, point, normal) -> np.ndarray:
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    d = np.abs((grid.grid_coordinates - np.asarray(point, float)) @ normal)
    return d.reshape(tuple(grid.resolution))


ONE_GROUP = {"A": (("rock2", 0.62), ("rock1", 0.31))}
TWO_GROUPS = {"Young": (("rock3", 0.74),), "Old": (("rock2", 0.52), ("rock1", 0.27))}
VERTICAL = ((0.5, 0.5, 0.5), (1.0, 0.0, 0.0))


def test_zone_cells_are_the_cells_within_the_margin_of_a_vertical_fault():
    plain = _compute(_frame(ONE_GROUP, {"F": VERTICAL}))
    frame = _frame(ONE_GROUP, {"F": VERTICAL})
    frame.set_fault_damage_zone("F", 0.1)
    result = _compute(frame)

    zone = result.get_damage_zone("F")
    assert zone.id == 3  # after the formations (rock1 = 1, rock2 = 2)
    assert [e.id for e in result["A"].structural_elements] == [e.id for e in plain["A"].structural_elements]

    expected = _distance_to_plane(result.grid, *VERTICAL) < 0.1  # |x - 0.5| in {0.025, 0.075, 0.125, ...}
    assert np.array_equal(result.lith_block == zone.id, expected)
    # Outside the zone nothing changes; the formations keep their surfaces.
    assert np.array_equal(result.lith_block[~expected], plain.lith_block[~expected])
    assert result["A"]["rock2"].vertices.keys() == plain["A"]["rock2"].vertices.keys()


def test_zone_follows_a_dipping_fault():
    fault = ((0.5, 0.5, 0.5), (np.sin(np.radians(60)), 0.0, np.cos(np.radians(60))))
    frame = _frame(ONE_GROUP, {"F": fault})
    frame.set_fault_damage_zone("F", 0.12)
    result = _compute(frame)

    d = _distance_to_plane(result.grid, *fault)
    in_zone = result.lith_block == result.get_damage_zone("F").id
    clear = np.abs(d - 0.12) > 0.02  # cells clearly inside or outside
    assert np.array_equal(in_zone[clear], (d < 0.12)[clear])


def test_zone_only_in_cut_groups_and_up_to_the_unconformity_on_both_sides():
    frame = _frame(TWO_GROUPS, {"F": VERTICAL})
    frame.set_fault_activity_by_group("F", "Old")  # the fault does not cut the young group
    frame.set_fault_damage_zone("F", 0.1)
    plain_frame = _frame(TWO_GROUPS, {"F": VERTICAL})
    plain_frame.set_fault_activity_by_group("F", "Old")
    plain = _compute(plain_frame)
    result = _compute(frame)

    zone_id = result.get_damage_zone("F").id
    near = _distance_to_plane(result.grid, *VERTICAL) < 0.1
    old_or_basement = lithology_group_index(plain, plain.lith_block) == 1
    assert np.array_equal(result.lith_block == zone_id, near & old_or_basement)

    # In every zone column, on both sides of the fault, the zone reaches from the
    # bottom right up to the first cell of the young group.
    young_ids = [e.id for e in plain["Young"].structural_elements]
    nx = result.grid.resolution[0]
    columns = [i for i in range(nx) if near[i, 0, 0]]
    xs = result.grid.gridx[columns]
    assert (xs < 0.5).any() and (xs > 0.5).any()
    for i in columns:
        for j in range(result.grid.resolution[1]):
            col = result.lith_block[i, j, :]
            top = np.flatnonzero(col == zone_id).max()
            assert np.all(col[:top + 1] == zone_id)
            assert col[top + 1] in young_ids


def test_overlapping_zones_go_to_the_nearest_fault():
    faults = {"F1": ((0.35, 0.5, 0.5), (1.0, 0.0, 0.0)), "F2": ((0.65, 0.5, 0.5), (1.0, 0.0, 0.0))}
    frame = _frame(ONE_GROUP, faults)
    frame.set_fault_damage_zone("F1", 0.2)
    frame.set_fault_damage_zone("F2", 0.2)
    result = _compute(frame)

    d1 = _distance_to_plane(result.grid, *faults["F1"])
    d2 = _distance_to_plane(result.grid, *faults["F2"])
    id1, id2 = result.get_damage_zone("F1").id, result.get_damage_zone("F2").id
    # Zone ids follow the fault frame's order, after the formations (1, 2).
    order = [f.name for f in result.fault_frame.fault_elements]
    assert [result.get_damage_zone(name).id for name in order] == [3, 4]
    assert np.array_equal(result.lith_block == id1, (d1 < 0.2) & (d1 < d2))
    assert np.array_equal(result.lith_block == id2, (d2 < 0.2) & (d2 < d1))
    assert np.any((d1 < 0.2) & (d2 < 0.2))  # the zones do overlap


def test_mixed_model_only_the_fault_with_a_zone_gets_one():
    faults = {"F1": ((0.3, 0.5, 0.5), (1.0, 0.0, 0.0)), "F2": ((0.7, 0.5, 0.5), (1.0, 0.0, 0.0))}
    plain = _compute(_frame(ONE_GROUP, faults))
    frame = _frame(ONE_GROUP, faults)
    frame.set_fault_damage_zone("F2", 0.1)
    result = _compute(frame)

    assert result.get_damage_zone("F1") is None
    in_zone = result.lith_block == result.get_damage_zone("F2").id
    assert np.array_equal(in_zone, _distance_to_plane(result.grid, *faults["F2"]) < 0.1)
    assert np.array_equal(result.lith_block[~in_zone], plain.lith_block[~in_zone])


def test_no_damage_zones_leaves_the_model_unchanged():
    plain = _compute(_frame(ONE_GROUP, {"F": VERTICAL}))
    frame = _frame(ONE_GROUP, {"F": VERTICAL})
    frame.set_fault_damage_zone("F", 0.1)
    frame.set_fault_damage_zone("F", 0)
    assert np.array_equal(_compute(frame).lith_block, plain.lith_block)




# -----------------------------------------------------------------------------
# Boundary surfaces of the zones (MASKED and EXTENDED_MASKED meshes)
# -----------------------------------------------------------------------------
DZ = 1.0 / 15  # cell height of GRID


def _mesh(zone, kind):
    vertices, faces = zone.get_mesh(kind)
    assert len(faces) > 0, f"{zone.name} has an empty {kind} mesh"
    return np.asarray(vertices)


def test_boundary_is_two_sheets_at_the_margin_across_the_whole_model():
    frame = _frame(ONE_GROUP, {"F": VERTICAL})
    frame.set_fault_damage_zone("F", 0.1)
    zone = _compute(frame).get_damage_zone("F")

    masked = _mesh(zone, "masked")
    np.testing.assert_allclose(np.abs(masked[:, 0] - 0.5), 0.1, atol=0.01)
    assert (masked[:, 0] < 0.5).any() and (masked[:, 0] > 0.5).any()
    assert masked[:, 2].min() <= DZ and masked[:, 2].max() >= 1 - DZ  # the fault cuts the whole model

    extended = _mesh(zone, "extended_masked")
    np.testing.assert_allclose(np.abs(extended[:, 0] - 0.5), 0.1, atol=0.01)
    assert extended[:, 1].min() < 0 and extended[:, 1].max() > 1  # crosses the model box
    assert extended[:, 2].min() < 0 and extended[:, 2].max() > 1


def test_boundary_ends_at_the_unconformity_on_both_sides():
    frame = _frame(TWO_GROUPS, {"F": VERTICAL})
    frame.set_fault_activity_by_group("F", "Old")
    frame.set_fault_damage_zone("F", 0.1)
    zone = _compute(frame).get_damage_zone("F")
    z_unc = TWO_GROUPS["Young"][0][1]

    masked = _mesh(zone, "masked")
    for side in (masked[:, 0] < 0.5, masked[:, 0] > 0.5):
        assert side.any()
        assert masked[side, 2].max() <= z_unc + DZ
        assert masked[side, 2].max() >= z_unc - 2 * DZ

    extended = _mesh(zone, "extended_masked")
    for side in (extended[:, 0] < 0.5, extended[:, 0] > 0.5):
        assert z_unc < extended[side, 2].max() <= z_unc + 3 * DZ  # overshoots the unconformity a little
    assert extended[:, 1].min() < 0 and extended[:, 1].max() > 1


def test_overlapping_zones_keep_only_their_own_sheets_and_one_dividing_surface():
    faults = {"F1": ((0.35, 0.5, 0.5), (1.0, 0.0, 0.0)), "F2": ((0.65, 0.5, 0.5), (1.0, 0.0, 0.0))}
    frame = _frame(ONE_GROUP, faults)
    frame.set_fault_damage_zone("F1", 0.2)
    frame.set_fault_damage_zone("F2", 0.2)
    result = _compute(frame)
    m1 = _mesh(result.get_damage_zone("F1"), "masked")
    m2 = _mesh(result.get_damage_zone("F2"), "masked")

    near = lambda m, x: np.abs(m[:, 0] - x) < 0.02
    assert near(m1, 0.15).any() and near(m2, 0.85).any()  # outer sheets
    assert not near(m1, 0.55).any() and not near(m2, 0.45).any()  # inner sheets lie in the other zone
    first = result.fault_frame.fault_elements[0].name
    dividing = {name: near(_mesh(result.get_damage_zone(name), "masked"), 0.5).any() for name in ("F1", "F2")}
    assert dividing == {"F1": first == "F1", "F2": first == "F2"}  # on the first zone only


def test_no_zone_meshes_without_mesh_extraction():
    frame = _frame(ONE_GROUP, {"F": VERTICAL})
    frame.set_fault_damage_zone("F", 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = general.compute_structural_model(frame, extract_meshes=False, verbose=False).structural_frame
    zone = result.get_damage_zone("F")
    assert zone.vertices == {} and np.any(result.lith_block == zone.id)


# -----------------------------------------------------------------------------
# Everything that interprets lithology ids knows the damage zones
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def zone_model():
    """One group cut by a vertical fault with a damage zone (id 3), computed with meshes."""
    from core.object_components import StructuralModelResults
    frame = _frame(ONE_GROUP, {"F": VERTICAL})
    frame.set_fault_damage_zone("F", 0.1)
    return StructuralModelResults(structural_frame=_compute(frame))


def test_lithology_units_list_basement_formations_and_zones_in_id_order(zone_model):
    units = zone_model.structural_frame.lithology_units()
    assert [(u.id, u.name, u.group, u.damage_zone) for u in units] == [
        (0, "basement", None, False), (1, "rock1", "A", False), (2, "rock2", "A", False),
        (3, "F_damage_zone", None, True)]
    assert units[3].color == zone_model.structural_frame.get_damage_zone("F").color


def test_rock_units_for_simulation_include_the_zone(zone_model):
    from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import enumerate_rock_units
    assert enumerate_rock_units(zone_model) == [(0, "basement"), (1, "rock1"), (2, "rock2"), (3, "F_damage_zone")]


def test_plots_show_the_zone(zone_model, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from core.structural_modeling_components.structural_modeling_visualization import \
        structural_modeling_visualization as viz
    frame = zone_model.structural_frame
    id_to_color, id_to_label = viz._lithology_colors(frame)
    assert id_to_label[3] == "Damage zone | F_damage_zone" and id_to_color[3] == frame.get_damage_zone("F").color

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    viz.plot_structural_model_2D(frame)
    legend = [t.get_text() for t in plt.gcf().axes[0].get_legend().get_texts()]
    assert "F_damage_zone" in legend
    plt.close("all")

    plotter = viz.plot_structural_model_3D(frame, show=False, off_screen=True)
    assert any(getattr(actor, "prop", None) is not None and abs(actor.prop.opacity - 0.5) < 1e-9
               for actor in plotter.actors.values())  # the half-transparent zone boundary
    plotter.close()


def test_export_lists_the_zone_boundary(zone_model):
    import io
    import zipfile
    from core.structural_modeling_components.structural_model_export import export_structural_model
    with zipfile.ZipFile(io.BytesIO(export_structural_model(zone_model, "obj").getvalue())) as archive:
        table = archive.read("surfaces.csv").decode("utf-8")
    rows = [line.split(",") for line in table.strip().splitlines()]
    kinds = {row[1]: row[2] for row in rows[1:]}
    assert kinds["F_damage_zone"] == "damage_zone" and kinds["F"] == "fault" and kinds["rock1"] == "horizon"


def test_implicit_mesh_has_a_block_for_the_zone_and_the_mesh_plot_labels_it(zone_model):
    from core.meshing_components.implicit.export_implicit import create_implicit_structured_mesh
    from core.meshing_components.meshing_visualization.meshing_visualization import plot_mesh_3d
    mesh = create_implicit_structured_mesh(geomodel_result=zone_model)
    block_ids = sorted({int(i) for arr in mesh.cell_data["block_id"] for i in np.unique(arr)})
    assert block_ids == [0, 1, 2, 3]
    plot_mesh_3d(mesh, zone_model, show_plotter=False).close()


# -----------------------------------------------------------------------------
# Octree grid
# -----------------------------------------------------------------------------
# Finest cells as GRID (20 x 8 x 16 here): cell centres at x = 0.025 + 0.05 k.
OCTREE = dict(extent=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), base_resolution=(5, 2, 4), max_level=2)


def _octree_frame(groups, faults):
    return _frame(groups, faults, grid=OctreeGrid(**OCTREE))


def _on_finest(frame, values):
    """Per-cell octree values on the finest cells, shape finest_resolution."""
    return to_regular(frame.grid, frame.cells, values)


def _finest_distance(frame, point, normal):
    return _distance_to_plane(frame.grid.equivalent_regular_grid(), point, normal)


def test_octree_zone_cells_are_the_cells_within_the_margin():
    frame = _octree_frame(ONE_GROUP, {"F": VERTICAL})
    frame.set_fault_damage_zone("F", 0.1)
    result = _compute(frame)

    zone = result.get_damage_zone("F")
    assert zone.id == 3
    in_zone = _on_finest(result, result.lith_block) == zone.id
    # Exact on the finest cells, although the stored cells are of different sizes.
    assert np.array_equal(in_zone, _finest_distance(result, *VERTICAL) < 0.1)
    assert len(np.unique(result.cells.level)) > 1


def test_octree_zone_reaches_the_unconformity_on_both_sides():
    frame = _octree_frame(TWO_GROUPS, {"F": VERTICAL})
    frame.set_fault_activity_by_group("F", "Old")
    frame.set_fault_damage_zone("F", 0.1)
    result = _compute(frame)

    zone_id = result.get_damage_zone("F").id
    lith = _on_finest(result, result.lith_block)
    near = _finest_distance(result, *VERTICAL) < 0.1
    young_ids = [e.id for e in result["Young"].structural_elements]
    assert np.array_equal(lith == zone_id, near & ~np.isin(lith, young_ids))
    xs = result.grid.equivalent_regular_grid().gridx
    columns = [i for i in range(lith.shape[0]) if near[i, 0, 0]]
    assert (xs[columns] < 0.5).any() and (xs[columns] > 0.5).any()
    for i in columns:
        for j in range(lith.shape[1]):
            top = np.flatnonzero(lith[i, j] == zone_id).max()
            assert np.all(lith[i, j, :top + 1] == zone_id) and lith[i, j, top + 1] in young_ids


def test_octree_overlapping_zones_go_to_the_nearest_fault():
    faults = {"F1": ((0.35, 0.5, 0.5), (1.0, 0.0, 0.0)), "F2": ((0.65, 0.5, 0.5), (1.0, 0.0, 0.0))}
    frame = _octree_frame(ONE_GROUP, faults)
    frame.set_fault_damage_zone("F1", 0.2)
    frame.set_fault_damage_zone("F2", 0.2)
    result = _compute(frame)

    lith = _on_finest(result, result.lith_block)
    d1, d2 = _finest_distance(result, *faults["F1"]), _finest_distance(result, *faults["F2"])
    assert np.array_equal(lith == result.get_damage_zone("F1").id, (d1 < 0.2) & (d1 < d2))
    assert np.array_equal(lith == result.get_damage_zone("F2").id, (d2 < 0.2) & (d2 < d1))
    m1 = _mesh(result.get_damage_zone("F1"), "masked")
    assert not (np.abs(m1[:, 0] - 0.55) < 0.02).any()  # F1's inner sheet lies in F2's zone


def test_octree_boundary_surfaces():
    frame = _octree_frame(TWO_GROUPS, {"F": VERTICAL})
    frame.set_fault_activity_by_group("F", "Old")
    frame.set_fault_damage_zone("F", 0.1)
    zone = _compute(frame).get_damage_zone("F")
    z_unc = TWO_GROUPS["Young"][0][1]

    masked = _mesh(zone, "masked")
    np.testing.assert_allclose(np.abs(masked[:, 0] - 0.5), 0.1, atol=0.01)
    for side in (masked[:, 0] < 0.5, masked[:, 0] > 0.5):
        assert side.any() and z_unc - 2 * DZ <= masked[side, 2].max() <= z_unc + DZ
    extended = _mesh(zone, "extended_masked")
    np.testing.assert_allclose(np.abs(extended[:, 0] - 0.5), 0.1, atol=0.01)
    assert extended[:, 1].min() < 0 and extended[:, 1].max() > 1
    assert z_unc < extended[:, 2].max() <= z_unc + 3 * DZ


def test_unstructured_mesh_has_a_zone_volume_and_keeps_the_fault_as_2d_core(zone_model):
    from core.meshing_components.explicit.unstructured.mesh_data import create_unstructured_mesh_data
    mesh = create_unstructured_mesh_data(geomodel_result=zone_model, mesh_size=0.08, curve_mesh_size=5)
    zone_id = zone_model.structural_frame.get_damage_zone("F").id
    volume_ids = {int(np.unique(ids)[0]) for block, ids in zip(mesh.elements, mesh.cell_data["block_id"])
                  if block.type == "tetra"}
    assert zone_id in volume_ids and volume_ids <= {0, 1, 2, zone_id}  # the zone is a volume of its own
    # the fault surface stays a 2D block inside the zone
    assert any(block.type == "triangle" for block in mesh.elements)
    nodes = np.asarray(mesh.nodes)
    zone_tets = [np.asarray(b.data) for b, ids in zip(mesh.elements, mesh.cell_data["block_id"])
                 if b.type == "tetra" and int(np.unique(ids)[0]) == zone_id]
    centres = np.vstack([nodes[t].mean(axis=1) for t in zone_tets])
    assert np.mean(np.abs(centres[:, 0] - 0.5) < 0.1 + 0.05) > 0.95  # the zone volume lies within the margin


def test_mesh_plot_colours_each_block_by_its_rock_unit_not_its_position(zone_model):
    """The block order of a mesh need not follow the lithology ids (e.g. a damage zone meshed
    between formations): reversed blocks must keep their unit colours."""
    import pyvista as pv
    from core.object_components import MeshResults
    from core.meshing_components.implicit.export_implicit import create_implicit_structured_mesh
    from core.meshing_components.meshing_visualization.meshing_visualization import plot_mesh_3d
    mesh = create_implicit_structured_mesh(geomodel_result=zone_model)
    reversed_mesh = MeshResults(nodes=mesh.nodes, elements=mesh.elements[::-1], mesh_type=mesh.mesh_type,
                                point_sets=mesh.point_sets,
                                cell_data={k: v[::-1] for k, v in mesh.cell_data.items()})
    expected = {}
    for unit in zone_model.structural_frame.lithology_units():
        expected[unit.id] = "#808080" if unit.id == 0 else unit.color
    plotter = plot_mesh_3d(reversed_mesh, zone_model, show_plotter=False)
    actors = [a for a in plotter.renderer.actors.values() if isinstance(a, pv.Actor)]
    units = [int(np.unique(ids)[0]) for ids in reversed_mesh.cell_data["block_id"]]
    assert len(actors) == len(units)
    for actor, unit in zip(actors, units):
        assert actor.prop.color == pv.Color(expected[unit])
    plotter.close()


def test_3d_plot_shows_masked_zone_surfaces_for_mesh_types_a_zone_does_not_have(zone_model):
    """Zones store only masked and extended masked surfaces; other mesh types fall back to masked."""
    import pyvista as pv
    from core.structural_modeling_components.structural_objects.structural_objects import GeoMeshType
    from core.structural_modeling_components.structural_modeling_visualization.structural_modeling_visualization import (
        plot_structural_model_3D)
    zone = zone_model.structural_frame.damage_zones[0]
    assert len(zone.edges.get(GeoMeshType.UNMASKED, ())) == 0
    counts = {}
    for mesh_type in (GeoMeshType.MASKED, GeoMeshType.UNMASKED):
        plotter = plot_structural_model_3D(zone_model.structural_frame, mesh_type=mesh_type, show_points=False,
                                           show_orientations=False, off_screen=True, show=False)
        counts[mesh_type] = sum(1 for a in plotter.renderer.actors.values()
                                if hasattr(a, "prop") and a.prop.color == pv.Color(zone.color))
        plotter.close()
    assert counts[GeoMeshType.MASKED] == counts[GeoMeshType.UNMASKED] >= 1


# -----------------------------------------------------------------------------
# Faults that end at the basement (StructuralFrame.set_fault_cuts_basement)
# -----------------------------------------------------------------------------
# The base of the oldest formation (= top of the basement) is offset by the fault:
# deeper on the left. Values lie between cell centres (multiples of 1/15 + 1/30).
BASE_LEFT, BASE_RIGHT, TOP = 0.267, 0.467, 0.735


def _offset_layers() -> InputData_StructuralElements:
    """rock2 above rock1 across the model; rock1's base (the basement top) at BASE_LEFT / BASE_RIGHT."""
    sp, ori = [], []
    for name, z_left, z_right in (("rock2", TOP, TOP), ("rock1", BASE_LEFT, BASE_RIGHT)):
        for x in np.r_[np.linspace(0.05, 0.4, 4), np.linspace(0.6, 0.95, 4)]:
            z = z_left if x < 0.5 else z_right
            for y in YS:
                sp.append({"X": x, "Y": y, "Z": z, "formation": name})
                ori.append({"X": x, "Y": y, "Z": z, "G_x": 0.0, "G_y": 0.0, "G_z": 1.0, "formation": name})
    return InputData_StructuralElements(name="layers", mapping_object={"A": ("rock2", "rock1")},
                                        surface_points=pd.DataFrame(sp), orientations=pd.DataFrame(ori))


def _offset_basement_frame(cuts_basement: bool, grid=None):
    frame = _frame(ONE_GROUP, {"F": VERTICAL}, grid=grid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = general.build_structural_frame(input_data_elements=_offset_layers(), grid=frame.grid,
                                               fault_model_results=_fault_model_of(frame))
    frame.set_fault_damage_zone("F", 0.1)
    frame.set_fault_cuts_basement("F", cuts_basement)
    return _compute(frame)


def _fault_model_of(frame):
    from core.object_components import FaultModelResults
    return FaultModelResults(fault_frame=frame.fault_frame)


def _expected_basement(grid: RegularGrid) -> np.ndarray:
    xyz = grid.grid_coordinates
    base = np.where(xyz[:, 0] < 0.5, BASE_LEFT, BASE_RIGHT)
    return (xyz[:, 2] < base).reshape(tuple(grid.resolution))


def test_a_fault_ending_at_the_basement_keeps_its_zone_out_of_the_basement_on_each_side():
    result = _offset_basement_frame(cuts_basement=False)
    zone_id = result.get_damage_zone("F").id
    near = _distance_to_plane(result.grid, *VERTICAL) < 0.1
    basement = _expected_basement(result.grid)
    assert np.array_equal(result.lith_block == zone_id, near & ~basement)
    assert np.array_equal(result.lith_block == 0, basement)  # the lithology of the formations is unchanged

    default = _offset_basement_frame(cuts_basement=True)
    assert np.array_equal(default.lith_block == default.get_damage_zone("F").id, near)


def test_a_fault_ending_at_the_basement_reaches_down_to_where_the_basement_is_on_both_sides():
    """Where the fault offsets the basement top, it must still separate rock1 (left) from the basement (right)."""
    result = _offset_basement_frame(cuts_basement=False)
    fault = result.fault_frame.get_element_by_name("F")
    masked = np.asarray(fault.get_mesh("masked")[0])
    assert BASE_LEFT - 2 * DZ <= masked[:, 2].min() <= BASE_LEFT + DZ  # the deeper basement top, not BASE_RIGHT
    extended = np.asarray(fault.get_mesh("extended_masked")[0])
    assert BASE_LEFT - 3 * DZ <= extended[:, 2].min() < BASE_LEFT  # overshoots the basement top a little

    zone_sheets = _mesh(result.get_damage_zone("F"), "masked")  # the zone ends per side
    for side, base in ((zone_sheets[:, 0] < 0.5, BASE_LEFT), (zone_sheets[:, 0] > 0.5, BASE_RIGHT)):
        assert side.any() and base - 2 * DZ <= zone_sheets[side, 2].min() <= base + DZ

    default = _offset_basement_frame(cuts_basement=True).fault_frame.get_element_by_name("F")
    assert np.asarray(default.get_mesh("masked")[0])[:, 2].min() <= DZ  # cuts the basement down to the bottom


def test_2d_plot_ends_the_fault_line_at_the_basement(monkeypatch):
    import matplotlib.pyplot as plt
    from core.structural_modeling_components.structural_modeling_visualization.structural_modeling_visualization \
        import plot_structural_model_2D
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    for cuts, lowest in ((True, DZ), (False, BASE_LEFT - 2 * DZ)):
        _, ax = plot_structural_model_2D(_offset_basement_frame(cuts), show_input_data=False, show=False)
        line_z = np.concatenate([p.vertices[:, 1] for c in ax.collections if hasattr(c, "get_paths")
                                 and c.get_zorder() == 10000 for p in c.get_paths() if len(p.vertices)])
        assert (line_z.min() <= lowest) if cuts else (lowest <= line_z.min() <= BASE_LEFT + DZ)
        plt.close("all")


def test_octree_fault_ending_at_the_basement():
    result = _offset_basement_frame(cuts_basement=False, grid=OctreeGrid(**OCTREE))
    lith = _on_finest(result, result.lith_block)
    finest = result.grid.equivalent_regular_grid()
    near = _distance_to_plane(finest, *VERTICAL) < 0.1
    basement = _expected_basement(finest)
    assert np.array_equal(lith == result.get_damage_zone("F").id, near & ~basement)
    masked = np.asarray(result.fault_frame.get_element_by_name("F").get_mesh("masked")[0])
    dz = 1.0 / finest.resolution[2]
    assert BASE_LEFT - 2 * dz <= masked[:, 2].min() <= BASE_LEFT + dz
