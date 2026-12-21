"""VTU export preserving the original per-element geological IDs."""
import io
import os
import tempfile
from typing import Dict, List, Optional

import meshio
import numpy as np
from py_api_wbgeo.nodesapi import BasicallyABufferedFile
from core.object_components import MeshResults


def _normalized_cell_data(elements, cell_data=None):
    """Return aligned cell arrays without modifying the input mesh.

    The original geological block_id is independent of the position of a
    topology-specific CellBlock. For older meshes with no block_id, retain
    the historical one-based, per-block numbering. physical_block_id keeps
    that numbering separately even when block_id identifies lithology.
    """
    result = {}
    for name, arrays in (cell_data or {}).items():
        if len(arrays) != len(elements):
            raise ValueError(f"cell_data[{name!r}] must contain one array per cell block")
        normalized = []
        for i, (block, values) in enumerate(zip(elements, arrays)):
            array = np.asarray(values)
            if array.ndim == 0 or array.shape[0] != len(block.data):
                raise ValueError(f"cell_data[{name!r}] does not align with cell block {i}")
            normalized.append(array.copy())
        result[name] = normalized

    physical = [
        np.full(len(block.data), i, dtype=np.int64)
        for i, block in enumerate(elements, 1)
    ]
    result.setdefault("physical_block_id", physical)
    result.setdefault("block_id", [array.copy() for array in physical])
    for i, array in enumerate(result["block_id"]):
        if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"cell_data['block_id'] must contain one integer ID per cell in block {i}")
    return result


class VTUInputs:
    """Construct a mixed-topology VTU mesh using meshio."""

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
            raise TypeError("elements_array must be List[meshio.CellBlock]")
        self.elements_block = elements
        self.elements = elements
        self.cell_data = _normalized_cell_data(elements, cell_data)

    def create_mesh(self) -> meshio.Mesh:
        # Keep the existing field name, but default it to the geological
        # labels rather than the topology-block position. The original
        # block_id and the physical_block_id are also exported explicitly.
        data = dict(self.cell_data)
        data.setdefault("gmsh:physical", [a.copy() for a in data["block_id"]])
        return meshio.Mesh(
            points=self.nodes,
            cells=[(cb.type, cb.data) for cb in self.elements],
            cell_data=data,
        )


def export_mesh_results_to_vtu(mesh: MeshResults) -> BasicallyABufferedFile:
    """Export a MeshResults object to one mixed-element VTU file."""
    if not hasattr(mesh, "nodes") or not hasattr(mesh, "elements"):
        raise ValueError("MeshResults must have 'nodes' and 'elements'")
    meshio_mesh = VTUInputs(
        mesh.nodes, mesh.elements, cell_data=getattr(mesh, "cell_data", None)
    ).create_mesh()

    with tempfile.NamedTemporaryFile(suffix=".vtu", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        meshio_mesh.write(tmp_path)
        with open(tmp_path, "rb") as f:
            buf = io.BytesIO(f.read())
        buf.filename = "mesh_export.vtu"
        return buf
    finally:
        os.remove(tmp_path)
