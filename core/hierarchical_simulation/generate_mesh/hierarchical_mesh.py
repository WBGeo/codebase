from typing import Tuple, Optional, Dict, Any, Union, List
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from py_api_wbgeo.nodesapi import wbgeo_component

from core.object_components import MeshResults, StructuralModelResults
from core.meshing_components.explicit.structured.mesh_data import create_structured_mesh_data
from core.meshing_components.explicit.unstructured.mesh_data import create_unstructured_mesh_data, meshit_coordinate_transform
from core.meshing_components.implicit.export_implicit import create_implicit_structured_mesh
from core.meshing_components.explicit.unstructured.mesh_data import (
    WellData, SourcesData, ShaftData, PlaneData, EllipseData, TriangulationData
)


def hierarchical_mesh(mesh1: MeshResults, mesh2: MeshResults) -> dict:
    """Couple independently generated meshes without changing their coordinates."""
    from core.meshing_components.explicit.unstructured.hierarchy_support import _domain_frame, _to_domain_local

    def metadata(mesh):
        if not hasattr(mesh, "hierarchy_extent") or not hasattr(mesh, "hierarchy_world_to_frame"):
            raise ValueError("Mesh lacks hierarchy metadata; regenerate using the updated mesh generator.")
        extent = np.asarray(mesh.hierarchy_extent, dtype=float)
        origin, basis, _ = _domain_frame(extent)
        if not np.isfinite(extent).all() or (extent.size == 6 and np.any(np.diag(basis) <= 0)):
            raise ValueError("Invalid hierarchy extent")
        matrix = np.asarray(mesh.hierarchy_world_to_frame, dtype=float)
        nodes = np.asarray(mesh.nodes, dtype=float)
        if nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes) or not np.isfinite(nodes).all():
            raise ValueError("Mesh nodes must be a nonempty finite N x 3 array")
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("Invalid hierarchy transformation")
        world = (np.c_[nodes, np.ones(len(nodes))] @ np.linalg.inv(matrix).T)[:, :3]
        return extent, matrix, nodes, world, origin, basis

    e1, m1, n1, w1, o1, b1 = metadata(mesh1)
    e2, m2, n2, w2, o2, b2 = metadata(mesh2)
    corners = o2 + np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)]) @ b2.T
    q = _to_domain_local(corners, e1)
    if not np.all((q >= -1e-8) & (q <= 1 + 1e-8)):
        raise ValueError("The second model/extent must be fully inside the first model/extent.")
    if abs(np.linalg.det(b1)) <= abs(np.linalg.det(b2)):
        raise ValueError("The first mesh must have a larger 3-D extent than the second.")
    if not getattr(mesh2, "point_sets", None):
        raise ValueError("mesh2 does not contain boundary point_sets.")
    tree = cKDTree(w1)
    big_to_small = m2 @ np.linalg.inv(m1)
    def rows(ids):
        xyz = n1[ids]
        return (np.c_[ids, xyz], np.c_[ids, (np.c_[xyz, np.ones(len(ids))] @ big_to_small.T)[:, :3]])
    big, small = {}, {}
    for face in ("left", "right", "front", "back", "bottom", "top"):
        ids = np.asarray(mesh2.point_sets.get(face, []), dtype=int)
        if np.any(ids < 0) or np.any(ids >= len(w2)):
            raise ValueError(f"mesh2.point_sets[{face!r}] contains invalid node IDs.")
        nearest = np.asarray(tree.query(w2[ids])[1], dtype=int) if ids.size else np.empty(0, dtype=int)
        big[face], small[face] = rows(nearest)
    q = _to_domain_local(w1, e2)
    inside_big, inside_small = rows(np.flatnonzero(np.all((q >= -1e-9) & (q <= 1+1e-9), axis=1)))
    return {"big_frame": big, "small_frame": small,
            "inside_nodes": {"big_frame": inside_big, "small_frame": inside_small},
            "transformation_parameters": {"world_to_big_matrix": m1.tolist(),
                "world_to_small_matrix": m2.tolist(), "big_to_small_matrix": big_to_small.tolist()}}


def transfer_golem_exodus_to_mesh2(
    mesh2,
    nodes_bcs,
    mesh1_exodus,
    output_dir,
    variables=("pore_pressure", "temperature"),
    time_index=-1,
):
    """Probe Mesh 1 Exodus FE fields at the actual Mesh 2 nodes.

    Produces one IC_<variable>.csv per field and six BC_<face>.csv files in
    output_dir. Each file starts with a # column-header line. Coordinates
    are in Mesh 2's FINAL frame, while probing occurs in Mesh 1's FINAL
    frame.  No nearest-neighbor field transfer or smoothing is performed.

    Requires VTK Python bindings. Raises on points outside the FE mesh;
    silently extrapolating would produce incorrect initial/boundary data.
    """
    try:
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy
    except ImportError as exc:
        raise ImportError("VTK is required: pip install vtk") from exc

    exodus = Path(mesh1_exodus).expanduser()
    if not exodus.is_file():
        raise FileNotFoundError(exodus)
    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)

    reader = vtk.vtkExodusIIReader()
    reader.SetFileName(str(exodus))
    reader.UpdateInformation()
    for var in variables:
        reader.SetPointResultArrayStatus(var, 1)
    times = reader.GetOutputInformation(0).Get(vtk.vtkStreamingDemandDrivenPipeline.TIME_STEPS())
    if times is not None and len(times):
        selected_time = list(times)[time_index]
        reader.UpdateTimeStep(float(selected_time))
    else:
        reader.Update()

    small_xyz = np.asarray(mesh2.nodes, dtype=float)
    if small_xyz.ndim != 2 or small_xyz.shape[1] != 3:
        raise ValueError("mesh2.nodes must be an N x 3 array")
    transform = np.asarray(
        nodes_bcs["transformation_parameters"]["big_to_small_matrix"],
        dtype=float,
    )
    if transform.shape != (4, 4):
        raise ValueError("big_to_small_matrix must be 4x4")
    small_to_big = np.linalg.inv(transform)
    big_xyz = (np.c_[small_xyz, np.ones(len(small_xyz))] @ small_to_big.T)[:, :3]

    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    for x, y, z in big_xyz:
        points.InsertNextPoint(float(x), float(y), float(z))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    verts = vtk.vtkCellArray()
    for i in range(len(big_xyz)):
        verts.InsertNextCell(1)
        verts.InsertCellPoint(i)
    poly.SetVerts(verts)

    probe = vtk.vtkCompositeDataProbeFilter()
    probe.SetInputData(poly)
    probe.SetSourceConnection(reader.GetOutputPort())
    probe.Update()
    result = probe.GetOutput()
    point_data = result.GetPointData()
    mask_array = point_data.GetArray("vtkValidPointMask")
    if mask_array is None:
        raise RuntimeError("VTK probe did not provide vtkValidPointMask")
    mask = vtk_to_numpy(mask_array).astype(bool)
    if not mask.all():
        bad = np.flatnonzero(~mask)
        raise ValueError(
            f"{len(bad)} / {len(mask)} Mesh 2 nodes are outside Mesh 1 "
            f"finite elements (first node indices: {bad[:12].tolist()}). "
            "Check Exodus coordinates and the hierarchy affine transform."
        )

    field_values = []
    for var in variables:
        array = point_data.GetArray(var)
        if array is None:
            available = [point_data.GetArrayName(i) for i in range(point_data.GetNumberOfArrays())]
            raise ValueError(f"Exodus nodal field {var!r} not found. Available: {available}")
        values = vtk_to_numpy(array)
        if values.ndim != 1 or len(values) != len(small_xyz):
            raise ValueError(f"Expected scalar nodal field for {var!r}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite values detected for {var!r}")
        field_values.append(values)

    transfer = np.column_stack([small_xyz, *field_values])
    column_names = ["x", "y", "z", *variables]
    face_names = ("left", "right", "front", "back", "bottom", "top")
    files = {}
    groups = {"inside": np.arange(len(small_xyz), dtype=int)}
    for face in face_names:
        ids = np.asarray(mesh2.point_sets.get(face, []), dtype=int)
        if ids.size == 0:
            raise ValueError(f"Mesh 2 face {face!r} has no nodes")
        if np.any(ids < 0) or np.any(ids >= len(small_xyz)):
            raise ValueError(f"Invalid node IDs in mesh2.point_sets[{face!r}]")
        groups[face] = np.unique(ids)

    # Initial conditions: one file per scalar field, containing ALL Mesh 2 nodes.
    # Boundary conditions: one file per physical face, containing all fields.
    # A comment-prefixed header is accepted by readers that ignore # lines.
    def _write_commented_csv(path, values, columns):
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("# " + ",".join(columns) + "\n")
            np.savetxt(handle, values, delimiter=",", fmt="%.17g")

    for var_index, var in enumerate(variables):
        # Use the requested short name for pore_pressure; preserve other
        # variable names to avoid accidental collisions.
        short_name = "pressure" if var == "pore_pressure" else str(var)
        path = output / f"IC_{short_name}.csv"
        _write_commented_csv(
            path, transfer[groups["inside"]][:, [0, 1, 2, 3 + var_index]],
            ["x", "y", "z", str(var)],
        )
        files[f"IC_{short_name}"] = path

    for face in face_names:
        path = output / f"BC_{face}.csv"
        _write_commented_csv(path, transfer[groups[face]], column_names)
        files[f"BC_{face}"] = path
    return files
