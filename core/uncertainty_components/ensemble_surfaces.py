"""
Surfaces of the realizations of a Structural Model Ensemble.

The lithology block gives each realization's units per cell; its boundaries are only as
fine as the cells. For smooth boundary lines (spaghetti plots) the ensemble also keeps
each realization's surfaces, as the structural model computed them:

- every unit boundary as it appears in the model (``GeoMeshType.MASKED``: cut at faults
  and where younger units erode it);
- every fault where it is active (``FaultMeshType.MASKED``).

The other mesh types are not kept: ``UNMASKED`` surfaces run on through eroded and
faulted parts, ``EXTENDED`` / ``EXTENDED_MASKED`` reach past the model extent (they are
for meshing), and ``COMBINED`` is traced from the lithology block, which is stored anyway.

A realization's surfaces are stored as one compressed blob: per surface the number of
vertices and triangles, then all vertices (float32, relative to the grid origin, so
large real-world coordinates keep their precision) and all triangles (int32).
"""

from __future__ import annotations

import zlib
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from core.object_components import StructuralModelResults
from core.structural_modeling_components.structural_objects.structural_objects import FaultMeshType, GeoMeshType

Mesh = Tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]

UNIT = "unit boundary"
FAULT = "fault"


class EnsembleSurface(BaseModel):
    """One surface kept per realization: a unit boundary (top of the unit) or a fault."""

    model_config = ConfigDict(frozen=True)

    name: str
    kind: Literal["unit boundary", "fault"]
    color: str


def surface_list(result: StructuralModelResults) -> List[EnsembleSurface]:
    """The surfaces of a structural model, in a fixed order: unit boundaries, then faults."""
    frame = result.structural_frame
    surfaces = [EnsembleSurface(name=e.name, kind=UNIT, color=e.color or "#000000")
                for g in frame.structural_groups for e in g.structural_elements]
    if frame.fault_frame is not None:
        surfaces += [EnsembleSurface(name=f.name, kind=FAULT, color=f.color or "#000000")
                     for f in frame.fault_frame.fault_elements]
    return surfaces


def surface_meshes(result: StructuralModelResults, surfaces: Sequence[EnsembleSurface]) -> List[Optional[Mesh]]:
    """
    The kept mesh of every listed surface (None where the model has none, e.g. computed
    without surface meshes, or the surface does not occur in this realization).
    """
    frame = result.structural_frame
    elements = {e.name: e for g in frame.structural_groups for e in g.structural_elements}
    faults = {f.name: f for f in frame.fault_frame.fault_elements} if frame.fault_frame is not None else {}
    meshes: List[Optional[Mesh]] = []
    for surface in surfaces:
        owner, key = ((elements.get(surface.name), GeoMeshType.MASKED) if surface.kind == UNIT
                      else (faults.get(surface.name), FaultMeshType.MASKED))
        if owner is None or key not in owner.vertices or key not in owner.edges:
            meshes.append(None)
        else:
            meshes.append((np.asarray(owner.vertices[key]), np.asarray(owner.edges[key])))
    return meshes


def has_any_mesh(meshes: Sequence[Optional[Mesh]]) -> bool:
    return any(m is not None and len(m[0]) for m in meshes)


def encode_surfaces(meshes: Sequence[Optional[Mesh]], origin: npt.ArrayLike) -> bytes:
    """One realization's surfaces as a compressed blob (see the module docstring)."""
    origin = np.asarray(origin, dtype=np.float64)
    sizes, vertices, faces = [], [], []
    for mesh in meshes:
        if mesh is None:
            sizes += [0, 0]
            continue
        v, f = np.asarray(mesh[0], dtype=np.float64).reshape(-1, 3), np.asarray(mesh[1]).reshape(-1, 3)
        sizes += [v.shape[0], f.shape[0]]
        vertices.append((v - origin).astype(np.float32))
        faces.append(f.astype(np.int32))
    header = np.array([len(meshes)] + sizes, dtype=np.int64).tobytes()
    body = b"".join(a.tobytes() for a in vertices) + b"".join(a.tobytes() for a in faces)
    return zlib.compress(header + body, 6)


def decode_surfaces(blob: bytes, origin: npt.ArrayLike) -> List[Optional[Mesh]]:
    """Inverse of :func:`encode_surfaces`; surfaces without triangles come back as None."""
    raw = zlib.decompress(blob)
    n = int(np.frombuffer(raw[:8], dtype=np.int64)[0])
    sizes = np.frombuffer(raw[8:8 + 16 * n], dtype=np.int64).reshape(n, 2)
    position = 8 + 16 * n
    vertex_blocks = []
    for nv, _ in sizes:
        vertex_blocks.append(np.frombuffer(raw, dtype=np.float32, count=3 * nv, offset=position).reshape(nv, 3))
        position += 12 * int(nv)
    meshes: List[Optional[Mesh]] = []
    origin = np.asarray(origin, dtype=np.float64)
    for (nv, nf), v in zip(sizes, vertex_blocks):
        f = np.frombuffer(raw, dtype=np.int32, count=3 * nf, offset=position).reshape(nf, 3)
        position += 12 * int(nf)
        meshes.append((v.astype(np.float64) + origin, f.astype(np.int64)) if nf else None)
    return meshes


def section_segments(mesh: Optional[Mesh], axis: int, coordinate: float) -> npt.NDArray[np.float64]:
    """
    Where a triangulated surface cuts the plane ``x[axis] = coordinate``: line segments in
    the plane's two other coordinates (in axis order), shape (n, 2, 2).
    """
    if mesh is None or not len(mesh[1]):
        return np.empty((0, 2, 2))
    vertices, faces = mesh
    other = [k for k in range(3) if k != axis]
    tri = vertices[faces]                                     # (m, 3, 3)
    d = tri[:, :, axis] - coordinate                          # signed distance of each corner
    d = np.where(d == 0.0, 1e-12, d)                          # corners exactly on the plane count as above
    crossed = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
    tri, d = tri[crossed], d[crossed]
    points = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        t = d[:, a] / (d[:, a] - d[:, b])
        p = tri[:, a] + t[:, None] * (tri[:, b] - tri[:, a])
        points.append((p[:, other], (d[:, a] < 0) != (d[:, b] < 0)))
    # every crossed triangle has exactly two edges that cross the plane
    edges = np.stack([c for _, c in points], axis=1)          # (m, 3)
    coords = np.stack([p for p, _ in points], axis=1)         # (m, 3, 2)
    order = np.argsort(~edges, axis=1, kind="stable")[:, :2]
    return np.take_along_axis(coords, order[:, :, None], axis=1)
