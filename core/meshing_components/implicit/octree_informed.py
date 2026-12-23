"""Octree-informed rectilinear meshing with independently chosen resolution.

Axis spacing follows the density of maximum-level octree leaves, blended
with uniform spacing. Each output cell receives the lithology of the
original octree leaf containing its centre; the structural model is not
reinterpolated.

Unlike the conforming meshes in implic_octree.py, this size-controlled grid
can cross original octree geological interfaces. In particular, coarse grids
may shift layer boundaries or omit thin features. Use Create Octree Mesh
when preserving the geometry resolved by the original octree is essential.
"""

from typing import Tuple

import meshio
import numpy as np
import numpy.typing as npt
from py_api_wbgeo.nodesapi import wbgeo_component

from core import workbench_palette as palette
from core.meshing_components.explicit.unstructured.mesh_data import (
    build_point_sets,
    classify_boundary_nodes,
)
from core.meshing_components.pre_checks import pre_check_octree_grid
from core.object_components import MeshResults, MeshType, StructuralModelResults
from core.structural_modeling_components.structural_objects.grids.grid_classes import (
    OctreeCells,
    OctreeGrid,
)

FloatArray = npt.NDArray[np.float64]
_SPACING_ITERATIONS: int = 200


@wbgeo_component(
    description=(
        "Creates a size-controlled structured hexahedral mesh informed by "
        "octree refinement. Geological boundaries may be approximated."
    ),
    title="Create Octree-Informed Structured Mesh",
    color=palette.MESH,
    border_color=palette.BORDER,
    group="Meshing",
    positionInGroup=960,
    identifier="wbgeo::meshing_create_octree_informed_structured_mesh",
    return_name="Mesh",
    input_checks=[pre_check_octree_grid],
)
def create_octree_informed_structured_mesh(
    geomodel_result: StructuralModelResults,
    n_cells_x: int = 0,
    n_cells_y: int = 0,
    n_cells_z: int = 0,
    alpha: float = 0.7,
    max_growth: float = 1.3,
) -> MeshResults:
    """Create a rectilinear hexahedral mesh informed by octree refinement.

    Args:
        geomodel_result: A structural model computed on an OctreeGrid.
        n_cells_x: Cells along x; 0 for half the finest octree resolution.
            At most the finest resolution (cells are at least one finest cell).
        n_cells_y: Cells along y, as n_cells_x.
        n_cells_z: Cells along z, as n_cells_x.
        alpha: Interface-density weight in [0, 1]; 0 gives uniform spacing.
        max_growth: Maximum size ratio of neighbouring cells along an axis
            (>= 1).

    Returns:
        MeshResults tagged OCTREE_INFORMED, with hexahedra grouped by
        lithology ID and boundary point sets.

    Note:
        Cell-centre lithology assignment approximates geological boundaries.
        For exact preservation of the resolved octree interfaces, use
        create_octree_mesh instead.
    """
    pre_check_octree_grid(geomodel_result)
    frame = geomodel_result.structural_frame
    grid = frame.grid
    edges = octree_informed_edges(
        grid, frame.cells, (n_cells_x, n_cells_y, n_cells_z), alpha, max_growth
    )

    centers = [(e[:-1] + e[1:]) / 2 for e in edges]
    cx, cy, cz = np.meshgrid(*centers, indexing="ij")
    points_c = np.column_stack([cx.ravel(), cy.ravel(), cz.ravel()])
    owners = frame.cells.locate(grid, points_c)
    if np.any(owners < 0):
        raise ValueError("Octree leaves do not cover the informed mesh cell centres")
    block = np.asarray(frame.lith_block)[owners].astype(np.int64)

    nodes, hexahedra = _rectilinear_hexahedra(edges)
    cells: list[meshio.CellBlock] = []
    block_ids: list[npt.NDArray[np.int64]] = []
    for block_id in np.unique(block):
        members = hexahedra[block == block_id]
        cells.append(meshio.CellBlock("hexahedron", members))
        block_ids.append(np.full(len(members), block_id, dtype=np.int64))

    extent_mesh = np.array([edges[0][0], edges[0][-1], edges[1][0],
                            edges[1][-1], edges[2][0], edges[2][-1]])
    point_sets = build_point_sets(
        classify_boundary_nodes(nodes, extent_mesh), len(nodes)
    )
    return MeshResults(
        nodes=nodes,
        elements=cells,
        cell_data={"block_id": block_ids},
        point_sets=point_sets,
        mesh_type=MeshType.OCTREE_INFORMED,
    )


def octree_informed_edges(
    grid: OctreeGrid,
    cells: OctreeCells,
    n_cells: Tuple[int, int, int],
    alpha: float = 0.7,
    max_growth: float = 1.3,
) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """Return n+1 edge coordinates per axis, from interface-density spacing.

    Zero cell counts use half the finest resolution; positive counts must
    not exceed the finest resolution along that axis.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}.")
    if max_growth < 1.0 or np.isnan(max_growth):
        raise ValueError(f"max_growth must be at least 1, got {max_growth}.")

    finest = np.asarray(grid.finest_resolution, dtype=np.int64)
    fine = np.asarray(cells.level) == grid.max_level
    edges: list[FloatArray] = []
    for axis in range(3):
        n_finest = int(finest[axis])
        n = int(n_cells[axis]) or max(1, n_finest // 2)
        if not 1 <= n <= n_finest:
            raise ValueError(
                f"Cells along axis {'xyz'[axis]} must lie in [1, {n_finest}] "
                f"(the finest octree resolution), got {n}."
            )

        counts = np.bincount(
            np.asarray(cells.ijk)[fine, axis], minlength=n_finest
        ).astype(np.float64)
        density = (
            counts / counts.sum() if counts.sum() > 0
            else np.full(n_finest, 1.0 / n_finest)
        )
        weight = alpha * density + (1.0 - alpha) / n_finest

        low, high = grid.extent[2 * axis], grid.extent[2 * axis + 1]
        sizes = _equidistributed_sizes(weight, n, (high - low) / n_finest, max_growth)
        edges.append(low + np.concatenate([[0.0], np.cumsum(sizes)]))
        edges[-1][-1] = high
    return edges[0], edges[1], edges[2]


def _equidistributed_sizes(
    weight: FloatArray, n: int, h: float, max_growth: float
) -> FloatArray:
    """Equidistribute slab weights, then limit minimum size and growth."""
    length = h * weight.size
    cumulative = np.concatenate([[0.0], np.cumsum(weight)])
    slab_edges = np.arange(weight.size + 1) * h
    nodes = np.interp(np.linspace(0.0, cumulative[-1], n + 1), cumulative, slab_edges)
    sizes = np.diff(nodes)

    for _ in range(_SPACING_ITERATIONS):
        before = sizes.copy()
        sizes = np.maximum(sizes, h)
        for k in range(1, n):
            sizes[k] = max(sizes[k], sizes[k - 1] / max_growth)
        for k in range(n - 2, -1, -1):
            sizes[k] = max(sizes[k], sizes[k + 1] / max_growth)
        sizes *= length / sizes.sum()
        if np.allclose(sizes, before, rtol=1e-12, atol=0.0):
            break
    return sizes


def _rectilinear_hexahedra(
    edges: Tuple[FloatArray, FloatArray, FloatArray],
) -> Tuple[FloatArray, npt.NDArray[np.int64]]:
    """Create nodes and positively ordered HEX8 cells in (i, j, k) order."""
    nx, ny, nz = (len(e) - 1 for e in edges)
    gx, gy, gz = np.meshgrid(*edges, indexing="ij")
    nodes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float64)

    def node(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return (i * (ny + 1) + j) * (nz + 1) + k

    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
    ))
    hexahedra = np.column_stack([
        node(i, j, k),
        node(i + 1, j, k),
        node(i + 1, j + 1, k),
        node(i, j + 1, k),
        node(i, j, k + 1),
        node(i + 1, j, k + 1),
        node(i + 1, j + 1, k + 1),
        node(i, j + 1, k + 1),
    ]).astype(np.int64)
    return nodes, hexahedra
