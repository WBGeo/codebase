"""
Regression tests for the unified octree component and the direct conforming
mesh modes (hex, tet and mix). Informed-specific geometry is tested separately.
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace
from itertools import product

import numpy as np
import pandas as pd
import pytest

from core.meshing_components.implicit.implic_octree import (
    create_octree_mesh, OctreeElementType, cartesian_hex_elements, quality_leaf_elements,
    check_face_conformity, mesh_minimum_angle, mesh_maximum_hex_aspect_ratio,
    group_elements_by_lithology,
)
from core.meshing_components.mesh_format.exodus.Exo_format import exodus_type_for, export_mesh_results_to_exodus
from core.meshing_components.mesh_format.mesh_export import export_mesh_results, MeshFormatType
from core.object_components import InputData_StructuralElements, MeshType, StructuralModelResults
from core.structural_modeling_components import general
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid

INTERFACE_Z = 0.53  # the upper of two horizontal surfaces


def _layers() -> InputData_StructuralElements:
    xs = np.linspace(0.05, 0.95, 5)
    rows = [{"X": float(x), "Y": float(y), "Z": z, "formation": name}
            for name, z in (("top", INTERFACE_Z), ("bottom", 0.21)) for x in xs for y in xs]
    return InputData_StructuralElements(
        name="layers", mapping_object={"Series": ("top", "bottom")}, surface_points=pd.DataFrame(rows),
        orientations=pd.DataFrame([dict(r, G_x=0.0, G_y=0.0, G_z=1.0) for r in rows]))


def _compute(grid) -> StructuralModelResults:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = general.build_structural_frame(input_data_elements=_layers(), grid=grid)
        return general.compute_structural_model(frame, extract_meshes=False, verbose=False)


@pytest.fixture(scope="module")
def octree_result() -> StructuralModelResults:
    return _compute(OctreeGrid(extent=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), base_resolution=(2, 2, 2), max_level=2))


@pytest.fixture(scope="module")
def invalid_octree_inputs(octree_result):
    """Reuse the two invalid models across all four method checks."""
    grid = octree_result.structural_frame.grid
    regular_model = _compute(grid.equivalent_regular_grid())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uncomputed_model = StructuralModelResults(
            structural_frame=general.build_structural_frame(input_data_elements=_layers(), grid=grid))
    return regular_model, uncomputed_model


@pytest.mark.parametrize("mode", ["hex", "tet", "mix", "informed"])
def test_only_models_on_a_computed_octree_are_accepted(invalid_octree_inputs, mode):
    regular_model, uncomputed_model = invalid_octree_inputs
    with pytest.raises(ValueError, match="OctreeGrid"):
        create_octree_mesh(regular_model, mesh_type=mode)
    with pytest.raises(ValueError, match="not been computed"):
        create_octree_mesh(uncomputed_model, mesh_type=mode)


def _adaptive_leaves():
    # Two coarse unit cubes and one refined cube. Fixed geometry guarantees
    # a hanging-face transition and untouched hexahedra irrespective of geology.
    grid = SimpleNamespace(extent=(0, 3, 0, 1, 0, 1), max_level=1,
                           finest_resolution=(6, 2, 2), origin=(0, 0, 0), finest_spacing=(0.5, 0.5, 0.5))
    cells = SimpleNamespace(
        level=np.array([0, 0] + [1]*8, dtype=int),
        ijk=np.array([(0, 0, 0), (1, 0, 0)] + list(product((4, 5), (0, 1), (0, 1))), dtype=int),
    )
    return grid, cells


def _volume(nodes, kind, conn):
    xyz = nodes[conn]
    if kind == "hexahedron":
        return np.prod(np.ptp(xyz, axis=1), axis=1)
    def tet(p):
        return np.abs(np.linalg.det(p[:, 1:] - p[:, :1])) / 6.0
    if kind == "tetra":
        return tet(xyz)
    if kind == "pyramid":
        return tet(xyz[:, [0, 1, 2, 4]]) + tet(xyz[:, [0, 2, 3, 4]])
    raise AssertionError(kind)


@pytest.mark.parametrize("mode,types", [
    ("hex", {"hexahedron"}), ("tet", {"tetra"}), ("mix", {"hexahedron", "tetra", "pyramid"}),
])
def test_adaptive_geometry_is_conforming_conserves_leaf_volume_and_meets_quality(mode, types):
    grid, leaves = _adaptive_leaves()
    if mode == "hex":
        nodes, groups = cartesian_hex_elements(grid, leaves, max_aspect_ratio=2)
    else:
        nodes, groups = quality_leaf_elements(grid, leaves, {"tet": "tetra", "mix": "mixed"}[mode],
                                              min_angle_degrees=30, max_cells=10000)
    blocks = [(kind, conn) for kind, conn, _ in groups]
    assert {kind for kind, _ in blocks} == types
    assert len(np.unique(nodes, axis=0)) == len(nodes)
    assert all(n > 0 for n in check_face_conformity(nodes, blocks))
    assert min(mesh_minimum_angle(nodes, blocks).values()) >= 30 - 1e-8
    leaf_volume = np.zeros(len(leaves.level))
    for kind, conn, parent in groups:
        volume = _volume(nodes, kind, conn)
        assert np.all(volume > 0)
        np.add.at(leaf_volume, parent, volume)
    np.testing.assert_allclose(leaf_volume, 1.0 / 8.0**leaves.level)
    assert leaf_volume.sum() == pytest.approx(3.0)

    labels = np.array([0, 1] + [2]*8)
    grouped = group_elements_by_lithology(groups, labels)
    assert [label for label, *_ in grouped] == sorted(label for label, *_ in grouped)
    for label, _, conn, parent in grouped:
        assert len(conn) == len(parent)
        assert np.all(labels[parent] == label)


@pytest.mark.parametrize("mode,allowed", [
    ("hex", {"hexahedron"}), ("tet", {"tetra"}), ("mix", {"hexahedron", "tetra", "pyramid"}),
])
def test_create_octree_mesh_preserves_geology_boundaries_and_topology(octree_result, mode, allowed):
    frame = octree_result.structural_frame
    mesh = create_octree_mesh(octree_result, mesh_type=mode, min_angle_degrees=20,
                              max_aspect_ratio=2, max_cells=100000)
    assert mesh.mesh_type == MeshType.OCTREE
    assert mesh.elements and {b.type for b in mesh.elements} <= allowed
    assert len(mesh.elements) == len(mesh.cell_data["block_id"])
    labels = []
    for block, ids in zip(mesh.elements, mesh.cell_data["block_id"]):
        assert block.dim == 3 and len(block.data) == len(ids) > 0
        assert np.unique(ids).size == 1
        labels.append(int(ids[0]))
        centers = mesh.nodes[block.data].mean(axis=1)
        np.testing.assert_array_equal(ids, np.asarray(frame.lith_block)[frame.cells.locate(frame.grid, centers)])
    assert labels == sorted(labels)
    assert set(labels) == set(np.unique(frame.lith_block))
    if mode == "mix":
        for ids, layer in zip(mesh.cell_data["block_id"], mesh.cell_data["geological_layer"]):
            assert np.unique(layer).size == 1
            assert np.all(layer == sorted(set(labels)).index(int(ids[0])) + 1)
    blocks = [(b.type, b.data) for b in mesh.elements]
    assert all(n > 0 for n in check_face_conformity(mesh.nodes, blocks))
    assert sum(_volume(mesh.nodes, kind, conn).sum() for kind, conn in blocks) == pytest.approx(1.0)
    for name, axis, coordinate in [("left", 0, 0), ("right", 0, 1),
                                   ("front", 1, 0), ("back", 1, 1),
                                   ("bottom", 2, 0), ("top", 2, 1)]:
        expected = np.flatnonzero(np.isclose(mesh.nodes[:, axis], coordinate))
        np.testing.assert_array_equal(np.sort(mesh.point_sets[name]), expected)
    assert set(mesh.point_sets) == {"left", "right", "front", "back", "bottom", "top"}


def test_hex_aspect_ratio_limits_physical_lengths_and_preserves_coarse_boundaries():
    grid = SimpleNamespace(extent=(0, 12, 0, 1, 0, 1), max_level=1,
                           finest_resolution=(2, 2, 2), origin=(0, 0, 0), finest_spacing=(6, 0.5, 0.5))
    leaves = SimpleNamespace(level=np.array([0]), ijk=np.array([[0, 0, 0]]))
    nodes, groups = cartesian_hex_elements(grid, leaves)
    assert mesh_maximum_hex_aspect_ratio(nodes, [(k,c) for k,c,_ in groups]) == pytest.approx(12)
    limited, groups = cartesian_hex_elements(grid, leaves, max_aspect_ratio=2)
    blocks = [(k,c) for k,c,_ in groups]
    assert mesh_maximum_hex_aspect_ratio(limited, blocks) <= 2 + 1e-10
    assert all(n > 0 for n in check_face_conformity(limited, blocks))
    assert np.all(groups[0][2] == 0)
    assert _volume(limited, *blocks[0]).sum() == pytest.approx(12)
    with pytest.raises(ValueError, match="max_aspect_ratio"):
        cartesian_hex_elements(grid, leaves, max_aspect_ratio=0.5)
    with pytest.raises(ValueError, match="max_cells"):
        cartesian_hex_elements(grid, leaves, max_aspect_ratio=2, max_cells=1)


@pytest.mark.parametrize("mode", ["hex", "tet", "mix"])
def test_cell_limit_is_enforced(octree_result, mode):
    with pytest.raises(ValueError, match="max_cells"):
        create_octree_mesh(octree_result, mesh_type=mode, max_cells=1)


@pytest.mark.parametrize("mode", ["tet", "mix"])
def test_invalid_angle_is_rejected(octree_result, mode):
    with pytest.raises(ValueError, match="min_angle_degrees"):
        create_octree_mesh(octree_result, mesh_type=mode, min_angle_degrees=90)


def test_octree_modes_and_provenance_are_distinct():
    assert {mode.value for mode in OctreeElementType} == {"hex", "tet", "mix", "informed"}
    assert MeshType.OCTREE.value == "octree"
    assert MeshType.OCTREE_INFORMED.value == "octree_informed"
    assert MeshType("octree_informed") is MeshType.OCTREE_INFORMED
    assert MeshType.OCTREE_INFORMED is not MeshType.OCTREE


def test_invalid_mesh_type_is_rejected(octree_result):
    with pytest.raises(ValueError, match="mesh_type"):
        create_octree_mesh(octree_result, mesh_type="prism")


@pytest.mark.parametrize("mode", ["hex", "tet", "mix", "informed"])
def test_exodus_export_keeps_all_volume_blocks(octree_result, mode, tmp_path):
    import netCDF4
    parameters = ({"n_cells_x": 2, "n_cells_y": 3, "n_cells_z": 2}
                  if mode == "informed" else {"min_angle_degrees": 20})
    mesh = create_octree_mesh(octree_result, mesh_type=mode, **parameters)
    expected_type = MeshType.OCTREE_INFORMED if mode == "informed" else MeshType.OCTREE
    assert mesh.mesh_type is expected_type
    assert exodus_type_for(mesh).value == "imp"
    path = tmp_path / "octree.exo"
    buf = export_mesh_results_to_exodus(mesh)
    path.write_bytes(buf.getvalue())
    buf.close()
    with netCDF4.Dataset(path) as ds:
        assert len(ds.dimensions["num_el_blk"]) == len(mesh.elements)
        np.testing.assert_array_equal(ds["eb_prop1"][:], np.arange(1, len(mesh.elements)+1))
        assert len(ds.dimensions["num_elem"]) == sum(len(b.data) for b in mesh.elements)
        assert len(ds.dimensions["num_side_sets"]) == 6
        assert len(ds.dimensions["num_node_sets"]) == 6


def test_mixed_exodus_layers_do_not_become_boundary_sets(tmp_path):
    """Regression for ParaView's Sets list and GOLEM's 1-based block numbering."""
    import netCDF4
    from core.meshing_components.implicit.implic_octree import _leaf_mesh_result
    from core.meshing_components.mesh_format.exodus.Exo_format import ExodusInput

    grid, leaves = _adaptive_leaves()
    nodes, groups = quality_leaf_elements(grid, leaves, "mixed", min_angle_degrees=30)
    # Arbitrary non-consecutive lithology IDs protect against confusing the
    # geological ID, layer ordinal and physical Exodus block ID.
    labels = np.array([3, 10] + [10]*8)
    mesh = _leaf_mesh_result(SimpleNamespace(grid=grid, cells=leaves, lith_block=labels),
                             nodes, groups, include_geological_layer=True)
    names = {3: "basement", 10: "rock1"}
    assert {block.type for block in mesh.elements} == {"hexahedron", "tetra", "pyramid"}
    expected_by_label = {label: [i for i, ids in enumerate(mesh.cell_data["block_id"], 1)
                                if int(ids[0]) == label] for label in names}

    def write(path, grouped):
        buf = export_mesh_results_to_exodus(mesh, group_by_lithology=grouped, lithology_names=names)
        path.write_bytes(buf.getvalue())
        buf.close()

    plain, grouped = tmp_path / "plain.exo", tmp_path / "grouped.exo"
    write(plain, False)
    write(grouped, True)

    def decode_rows(var):
        return [row.tobytes().decode().strip(" \x00") for row in var[:]]

    with netCDF4.Dataset(plain) as a, netCDF4.Dataset(grouped) as b:
        np.testing.assert_array_equal(a["eb_prop1"][:], b["eb_prop1"][:])
        np.testing.assert_array_equal(b["eb_prop1"][:], np.arange(1, len(mesh.elements)+1))
        assert len(b.dimensions["num_elem"]) == sum(len(block.data) for block in mesh.elements)
        assert "num_elem_sets" not in b.dimensions
        assert set(decode_rows(b["ss_names"])) == set(mesh.point_sets)
        assert set(decode_rows(b["ns_names"])) == set(mesh.point_sets)
        assert dict(zip(decode_rows(b["ss_names"]), b["ss_prop1"][:])) == dict(
            zip(decode_rows(b["ns_names"]), b["ns_prop1"][:]))
        assert decode_rows(b["name_elem_var"]) == ["geological_layer", "block_id"]
        for i, block in enumerate(mesh.elements, 1):
            np.testing.assert_array_equal(a[f"connect{i}"][:], b[f"connect{i}"][:])
            np.testing.assert_array_equal(b[f"connect{i}"][:], block.data + 1)
            np.testing.assert_array_equal(b[f"vals_elem_var2eb{i}"][0], mesh.cell_data["block_id"][i-1])
            np.testing.assert_array_equal(b[f"vals_elem_var1eb{i}"][0], mesh.cell_data["geological_layer"][i-1])
        assemblies = {var.getncattr("_name"): list(var[:]) for key, var in b.variables.items()
                      if key.startswith("assembly_entity")}
        assert assemblies == {f"{names[label]}_layer": ids for label, ids in expected_by_label.items()}

        # Every side uses its topology's *local* side index and physically
        # lies on its named boundary. The union of faces must cover that plane.
        physical_cells = [(block.type, row) for block in mesh.elements for row in block.data]
        for j, name in enumerate(decode_rows(b["ss_names"]), 1):
            elem_ids, side_ids = b[f"elem_ss{j}"][:], b[f"side_ss{j}"][:]
            used_nodes = set()
            boundary_nodes = set(mesh.point_sets[name])
            for elem_id, side_id in zip(elem_ids, side_ids):
                kind, row = physical_cells[int(elem_id)-1]
                face = set(row[list(ExodusInput.FACE_TABLES[kind][int(side_id)])])
                assert face <= boundary_nodes
                used_nodes.update(face)
            assert used_nodes == boundary_nodes

    # Public export must also include the same geological associations without
    # a manual grouping argument; the solver-oriented plain export is unchanged.
    public = tmp_path / "public.exo"
    with export_mesh_results(mesh, format=MeshFormatType.Exodus) as buf:
        public.write_bytes(buf.getvalue())
    with netCDF4.Dataset(public) as ds:
        assert set(decode_rows(ds["ss_names"])) == set(mesh.point_sets)
        assert "num_elem_sets" not in ds.dimensions
        layers = sorted(sorted(map(int, var[:])) for key, var in ds.variables.items()
                        if key.startswith("assembly_entity"))
        assert layers == sorted(expected_by_label.values())
        for i, block in enumerate(mesh.elements, 1):
            np.testing.assert_array_equal(ds[f"connect{i}"][:], block.data + 1)

    # VTM displays one block per geology, with no duplicated/missing cells.
    vtm = mesh.mesh
    assert vtm.n_blocks == len(names)
    for label in names:
        grid_ = vtm[f"Layer_{label}"]
        assert np.all(grid_.cell_data["block_id"] == label)
        assert grid_.n_cells == sum(len(mesh.elements[i-1].data) for i in expected_by_label[label])
