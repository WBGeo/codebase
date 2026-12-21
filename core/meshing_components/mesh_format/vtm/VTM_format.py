"""VTM export grouping mixed 3D elements by their original geological ID."""
import io
import os
import tempfile
import zipfile
from collections import defaultdict
from typing import Dict, List, Optional

import meshio
import numpy as np
import pyvista as pv
from core.object_components import MeshResults
from py_api_wbgeo.nodesapi import BasicallyABufferedFile
from core.meshing_components.mesh_format.vtu.VTU_format import _normalized_cell_data
from core.meshing_components.mesh_format.vtk.VTK_format import (
    MESHIO_TO_VTK,
    VTKInputs,
)


_VOLUME_TYPES = {
    "tetra", "tetra10", "hexahedron", "hexahedron20", "wedge", "pyramid",
}


class VTMInputs:
    """Build a MultiBlock dataset with one mixed grid per geological layer.

    For mixed 3D topology and supplied block_id arrays, group the volume
    elements by their geological IDs. For older or single-topology meshes,
    keep the previous one-grid-per-CellBlock layout. Lower-dimensional
    fault/surface/engineering blocks always remain separate.
    """

    def __init__(
        self,
        nodes,
        elements: List[meshio.CellBlock],
        output_filename: Optional[str] = None,
        cell_data: Optional[Dict] = None,
        group_by_lithology: Optional[bool] = None,
    ) -> None:
        self.nodes = np.asarray(nodes, dtype=float)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError("nodes must be Nx3 coordinates.")
        if not isinstance(elements, list):
            raise TypeError("elements_array must be List[meshio.CellBlock]")
        self.elements_block = elements
        self.elements = elements
        self.output_filename = output_filename
        self.cell_data = _normalized_cell_data(elements, cell_data)
        has_labels = cell_data is not None and "block_id" in cell_data
        volume_types = {b.type for b in elements if b.type in _VOLUME_TYPES and len(b.data)}
        if group_by_lithology is None:
            self.group_by_lithology = has_labels and len(volume_types) > 1
        else:
            if group_by_lithology and not has_labels:
                raise ValueError("Grouping the mixed VTM mesh requires cell_data['block_id']")
            self.group_by_lithology = group_by_lithology

    def _cell_block_type_to_vtk(self, meshio_type: str) -> int:
        if meshio_type not in MESHIO_TO_VTK:
            raise ValueError(f"Unsupported meshio cell type: {meshio_type}")
        return int(MESHIO_TO_VTK[meshio_type])

    def _grid(self, parts, compact=False):
        """Assemble selected cells and their aligned data without remeshing."""
        selected = [(self.elements[i].type, np.asarray(self.elements[i].data)[indices])
                    for i, indices in parts]
        data = {name: [arrays[i][indices] for i, indices in parts]
                for name, arrays in self.cell_data.items()}
        nodes = self.nodes
        if compact and selected:
            arrays = [conn for _, conn in selected]
            if any(not np.issubdtype(conn.dtype, np.integer)
                   or np.any(conn < 0) or np.any(conn >= len(nodes)) for conn in arrays):
                raise ValueError("Invalid connectivity in geological layer")
            # Remove unused points from each layer while preserving every
            # cell and the shared connectivity within that layer.
            used, inverse = np.unique(
                np.concatenate([conn.ravel() for conn in arrays]), return_inverse=True
            )
            nodes = nodes[used]
            offset = 0
            remapped = []
            for kind, conn in selected:
                count = conn.size
                remapped.append((kind, inverse[offset:offset + count].reshape(conn.shape)))
                offset += count
            selected = remapped
        blocks = [meshio.CellBlock(kind, conn) for kind, conn in selected]
        return VTKInputs(nodes, blocks, cell_data=data).create_mesh()

    def create_mesh(self) -> pv.MultiBlock:
        multi_block = pv.MultiBlock()

        if self.group_by_lithology:
            by_layer = defaultdict(list)
            other = []
            for i, block in enumerate(self.elements):
                self._cell_block_type_to_vtk(block.type)
                if block.type in _VOLUME_TYPES:
                    ids = self.cell_data["block_id"][i]
                    for layer in np.unique(ids):
                        by_layer[int(layer)].append((i, np.flatnonzero(ids == layer)))
                else:
                    other.append(i)
            for layer, parts in sorted(by_layer.items()):
                multi_block[f"Layer_{layer}"] = self._grid(parts, compact=True)
            for i in other:
                block = self.elements[i]
                multi_block[f"Block_{i}_{block.type}"] = self._grid(
                    [(i, np.arange(len(block.data)))]
                )
        else:
            for i, block in enumerate(self.elements):
                multi_block[f"Block_{i}_{block.type}"] = self._grid(
                    [(i, np.arange(len(block.data)))]
                )

        if self.output_filename:
            multi_block.save(self.output_filename)
        return multi_block

    def plot_mesh(self) -> None:
        if not self.output_filename:
            raise ValueError("No output filename specified for plot.")
        pv.read(self.output_filename).plot(show_edges=True)


def export_mesh_results_to_vtm(mesh: MeshResults) -> BasicallyABufferedFile:
    """Export VTM and its referenced VTU files in the original ZIP layout."""
    if not hasattr(mesh, "nodes") or not hasattr(mesh, "elements"):
        raise ValueError("MeshResults must have 'nodes' and 'elements' attributes.")
    mesh_name = getattr(mesh, "name", "mesh").replace(" ", "_")

    with tempfile.TemporaryDirectory() as tmp_dir:
        vtm_path = os.path.join(tmp_dir, f"{mesh_name}.vtm")
        VTMInputs(
            mesh.nodes, mesh.elements, output_filename=vtm_path,
            cell_data=getattr(mesh, "cell_data", None),
        ).create_mesh()

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(tmp_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    zf.write(full_path, os.path.relpath(full_path, tmp_dir))
        zip_buffer.seek(0)
        zip_buffer.filename = f"{mesh_name}.vtm.zip"
        return zip_buffer
