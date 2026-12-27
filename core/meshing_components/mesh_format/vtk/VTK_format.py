"""Legacy VTK export preserving mixed elements and cell metadata."""
import io
import os
import tempfile
from typing import Dict, List, Optional

import meshio
import numpy as np
import pyvista as pv
from py_api_wbgeo.nodesapi import BasicallyABufferedFile
from core.object_components import MeshResults
from core.meshing_components.mesh_format.vtu.VTU_format import _normalized_cell_data


MESHIO_TO_VTK = {
    "vertex": pv.CellType.VERTEX,
    "line": pv.CellType.LINE,
    "triangle": pv.CellType.TRIANGLE,
    "quad": pv.CellType.QUAD,
    "tetra": pv.CellType.TETRA,
    "tetra10": pv.CellType.QUADRATIC_TETRA,
    "hexahedron": pv.CellType.HEXAHEDRON,
    "hexahedron20": pv.CellType.QUADRATIC_HEXAHEDRON,
    "wedge": pv.CellType.WEDGE,
    "pyramid": pv.CellType.PYRAMID,
}

_CELL_WIDTH = {
    "vertex": 1, "line": 2, "triangle": 3, "quad": 4,
    "tetra": 4, "tetra10": 10, "hexahedron": 8, "hexahedron20": 20,
    "wedge": 6, "pyramid": 5,
}


class VTKInputs:
    """Build a PyVista UnstructuredGrid with mixed element types."""

    def __init__(
        self,
        nodes,
        elements: List[meshio.CellBlock],
        cell_data: Optional[Dict] = None,
    ) -> None:
        self.nodes = np.asarray(nodes, dtype=float)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError("nodes must be Nx3 coordinates.")
        if not isinstance(elements, list):
            raise TypeError("elements must be List[meshio.CellBlock]")
        self.elements = elements
        self.cell_data = _normalized_cell_data(elements, cell_data)

    def create_mesh(self) -> pv.UnstructuredGrid:
        packed, cell_types = [], []
        for cb in self.elements:
            if cb.type not in MESHIO_TO_VTK:
                raise ValueError(f"Unsupported cell type: {cb.type}")
            conn = np.asarray(cb.data)
            width = _CELL_WIDTH[cb.type]
            if (conn.ndim != 2 or conn.shape[1] != width
                    or not np.issubdtype(conn.dtype, np.integer)
                    or np.any(conn < 0) or np.any(conn >= len(self.nodes))):
                raise ValueError(f"Invalid connectivity for {cb.type}")
            packed.append(np.column_stack((
                np.full(len(conn), width, dtype=np.int64),
                conn.astype(np.int64, copy=False),
            )).ravel())
            cell_types.append(np.full(len(conn), MESHIO_TO_VTK[cb.type], dtype=np.uint8))

        grid = pv.UnstructuredGrid(
            np.concatenate(packed) if packed else np.empty(0, dtype=np.int64),
            np.concatenate(cell_types) if cell_types else np.empty(0, dtype=np.uint8),
            self.nodes,
        )

        data = dict(self.cell_data)
        # Keep the familiar RegionId array consistent with source geology.
        data.setdefault("RegionId", data["block_id"])
        for name, arrays in data.items():
            if arrays and grid.n_cells:
                grid.cell_data[name] = np.concatenate(arrays, axis=0)
        return grid


def export_mesh_results_to_vtk(mesh: MeshResults) -> BasicallyABufferedFile:
    """Export a mixed WBGeo mesh to one legacy VTK file."""
    if not hasattr(mesh, "nodes") or not hasattr(mesh, "elements"):
        raise ValueError("MeshResults must have 'nodes' and 'elements'")
    grid = VTKInputs(
        mesh.nodes, mesh.elements, cell_data=getattr(mesh, "cell_data", None)
    ).create_mesh()

    with tempfile.NamedTemporaryFile(suffix=".vtk", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        grid.save(tmp_path)
        with open(tmp_path, "rb") as f:
            buf = io.BytesIO(f.read())
        buf.filename = "mesh_export.vtk"
        return buf
    finally:
        os.remove(tmp_path)
