"""Regression coverage for the informed mode of the unified octree mesher.

The synthetic adaptive leaves avoid dependence on geological interpolation
or example files and provide a deterministic refinement pattern. The original
Python function is retained and must produce the same mesh as the unified
entry point.
"""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from core.meshing_components.implicit.implic_octree import create_octree_mesh
from core.meshing_components.implicit.octree_informed import (
    create_octree_informed_structured_mesh,
    octree_informed_edges,
)
from core.meshing_components.mesh_format.mesh_export import MeshFormatType, export_mesh_results
from core.object_components import MeshType
from core.structural_modeling_components.structural_objects.grids.grid_classes import (
    OctreeCells, OctreeGrid,
)


@pytest.fixture
def adaptive_model():
    grid = OctreeGrid(
        extent=(0., 4., 0., 4., 0., 4.), base_resolution=(1, 1, 1), max_level=2
    )
    # Seven level-1 leaves plus eight children of the remaining level-1 leaf.
    ijk = list(product(range(2), repeat=3))
    ijk.remove((0, 0, 0))
    levels = [1] * len(ijk) + [2] * 8
    ijk += list(product(range(2), repeat=3))
    cells = OctreeCells(
        level=np.array(levels, dtype=np.uint8), ijk=np.array(ijk, dtype=np.int32)
    )
    labels = np.array([int(index[2] > 0) for index in ijk], dtype=np.int64)
    return SimpleNamespace(
        structural_frame=SimpleNamespace(grid=grid, cells=cells, lith_block=labels)
    )


@pytest.mark.parametrize("requested, expected", [
    ((0, 0, 0), (2, 2, 2)),
    ((2, 3, 2), (2, 3, 2)),
    ((4, 4, 4), (4, 4, 4)),
])
def test_informed_resolution_independent_of_octree_leaves(adaptive_model, requested, expected):
    mesh = create_octree_mesh(
        adaptive_model, mesh_type="informed",
        n_cells_x=requested[0], n_cells_y=requested[1], n_cells_z=requested[2],
    )
    assert mesh.mesh_type is MeshType.OCTREE_INFORMED
    assert {block.type for block in mesh.elements} == {"hexahedron"}
    assert sum(len(block.data) for block in mesh.elements) == np.prod(expected)
    assert len(mesh.nodes) == np.prod(np.array(expected) + 1)
    assert len(np.unique(mesh.nodes, axis=0)) == len(mesh.nodes)
    for axis, n in enumerate(expected):
        assert len(np.unique(mesh.nodes[:, axis])) == n + 1
        assert mesh.nodes[:, axis].min() == 0.
        assert mesh.nodes[:, axis].max() == 4.
    volumes = np.concatenate([
        np.prod(np.ptp(mesh.nodes[block.data], axis=1), axis=1)
        for block in mesh.elements
    ])
    assert np.all(volumes > 0)
    assert volumes.sum() == pytest.approx(64.)


def test_informed_lithology_is_assigned_at_cell_centres(adaptive_model):
    frame = adaptive_model.structural_frame
    mesh = create_octree_mesh(
        adaptive_model, mesh_type="informed", n_cells_x=2, n_cells_y=3, n_cells_z=2,
    )
    assert len(mesh.elements) == len(mesh.cell_data["block_id"])
    for block, ids in zip(mesh.elements, mesh.cell_data["block_id"]):
        centres = mesh.nodes[block.data].mean(axis=1)
        expected = frame.lith_block[frame.cells.locate(frame.grid, centres)]
        np.testing.assert_array_equal(ids, expected)
        assert np.unique(ids).size == 1
    assert "geological_layer" not in mesh.cell_data


def test_informed_spacing_uniform_when_alpha_is_zero(adaptive_model):
    frame = adaptive_model.structural_frame
    edges = octree_informed_edges(frame.grid, frame.cells, (2, 3, 4), alpha=0.)
    for edge, n in zip(edges, (2, 3, 4)):
        np.testing.assert_allclose(edge, np.linspace(0., 4., n + 1))


def test_informed_spacing_follows_refinement_without_exceeding_growth_limit(adaptive_model):
    frame = adaptive_model.structural_frame
    edges = octree_informed_edges(frame.grid, frame.cells, (2, 2, 2), alpha=0.7, max_growth=1.3)
    for edge in edges:
        assert edge[0] == 0. and edge[-1] == 4.
        widths = np.diff(edge)
        # Refinement is concentrated on the low-coordinate half of each axis.
        assert widths[0] < widths[1]
        assert widths.min() >= 1. - 1e-10
        assert widths[1] / widths[0] <= 1.3 + 1e-10


@pytest.mark.parametrize("kwargs, message", [
    ({"alpha": -0.1}, "alpha"),
    ({"alpha": 1.1}, "alpha"),
    ({"max_growth": 0.9}, "max_growth"),
    ({"n_cells_x": -1}, "axis x"),
    ({"n_cells_y": 5}, "axis y"),
    ({"n_cells_z": 5}, "axis z"),
])
def test_informed_rejects_out_of_range_parameters(adaptive_model, kwargs, message):
    with pytest.raises(ValueError, match=message):
        create_octree_mesh(adaptive_model, mesh_type="informed", **kwargs)


def test_informed_boundary_point_sets(adaptive_model):
    mesh = create_octree_mesh(
        adaptive_model, mesh_type="informed", n_cells_x=2, n_cells_y=3, n_cells_z=2,
    )
    boundaries = [
        ("left", 0, 0.), ("right", 0, 4.),
        ("front", 1, 0.), ("back", 1, 4.),
        ("bottom", 2, 0.), ("top", 2, 4.),
    ]
    assert set(mesh.point_sets) == {name for name, _, _ in boundaries}
    for name, axis, coordinate in boundaries:
        np.testing.assert_array_equal(
            np.sort(mesh.point_sets[name]), np.flatnonzero(mesh.nodes[:, axis] == coordinate)
        )


def test_informed_exodus_retains_volume_blocks_and_boundaries(adaptive_model, tmp_path):
    import netCDF4

    mesh = create_octree_mesh(
        adaptive_model, mesh_type="informed", n_cells_x=2, n_cells_y=3, n_cells_z=2,
    )
    path = tmp_path / "informed.exo"
    with export_mesh_results(mesh, format=MeshFormatType.Exodus) as result:
        path.write_bytes(result.getvalue())
    with netCDF4.Dataset(path) as ds:
        assert len(ds.dimensions["num_el_blk"]) == len(mesh.elements)
        assert len(ds.dimensions["num_elem"]) == 12
        assert len(ds.dimensions["num_side_sets"]) == 6
        assert len(ds.dimensions["num_node_sets"]) == 6
        np.testing.assert_array_equal(ds["eb_prop1"][:], np.arange(1, len(mesh.elements) + 1))
        for i, block in enumerate(mesh.elements, 1):
            np.testing.assert_array_equal(ds[f"connect{i}"][:], block.data + 1)
        for key in ("ns_names", "ss_names"):
            names = {row.tobytes().decode().strip(" \x00") for row in ds[key][:]}
            assert names == set(mesh.point_sets)
        assert not any(key.startswith("assembly_entity") for key in ds.variables)



@pytest.mark.parametrize("kwargs", [
    {},
    {"n_cells_x": 2, "n_cells_y": 3, "n_cells_z": 2,
     "alpha": 0.3, "max_growth": 2.0},
    {"n_cells_x": 4, "n_cells_y": 2, "n_cells_z": 1,
     "alpha": 0.0, "max_growth": 1.0},
])
def test_unified_informed_matches_original_mesher(adaptive_model, kwargs):
    """The new method is only a dispatcher; preserve the standalone Python API."""
    original = create_octree_informed_structured_mesh(adaptive_model, **kwargs)
    unified = create_octree_mesh(adaptive_model, mesh_type="informed", **kwargs)

    assert original.mesh_type is MeshType.OCTREE_INFORMED
    assert unified.mesh_type is MeshType.OCTREE_INFORMED
    assert MeshType("octree_informed") is MeshType.OCTREE_INFORMED
    assert MeshType.OCTREE_INFORMED is not MeshType.OCTREE
    np.testing.assert_array_equal(unified.nodes, original.nodes)
    assert len(unified.elements) == len(original.elements)
    for result, reference in zip(unified.elements, original.elements):
        assert result.type == reference.type
        np.testing.assert_array_equal(result.data, reference.data)
    assert set(unified.cell_data) == set(original.cell_data)
    for field in original.cell_data:
        assert len(unified.cell_data[field]) == len(original.cell_data[field])
        for result, reference in zip(unified.cell_data[field], original.cell_data[field]):
            np.testing.assert_array_equal(result, reference)
    assert set(unified.point_sets) == set(original.point_sets)
    for face in original.point_sets:
        np.testing.assert_array_equal(unified.point_sets[face], original.point_sets[face])


def test_informed_resolution_is_not_controlled_by_direct_mesh_parameters(adaptive_model):
    """The direct max_cells limit and quality controls must not affect informed."""
    mesh = create_octree_mesh(
        adaptive_model, mesh_type="informed", n_cells_x=2, n_cells_y=3, n_cells_z=2,
        max_cells=1, min_angle_degrees=90.0, max_aspect_ratio=0.5,
    )
    assert mesh.mesh_type is MeshType.OCTREE_INFORMED
    assert sum(len(block.data) for block in mesh.elements) == 12
