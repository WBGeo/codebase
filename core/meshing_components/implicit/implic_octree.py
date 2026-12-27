"""Implicit octree meshing: direct hex, tet and mixed, or octree-informed.

Rectangular hexahedra, quality-controlled tetrahedra and compact mixed
hexahedral/tetrahedral/pyramidal meshes retain the original leaf index
of every direct mesh element. The informed option delegates to the original
size-controlled rectilinear mesher. No explicit engineering elements.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from enum import StrEnum
from itertools import permutations, product
from types import SimpleNamespace
from typing import Annotated, Iterable, Sequence
import logging

import numpy as np
import numpy.typing as npt
import meshio

from pydantic import BaseModel, Field
from py_api_wbgeo import smartcontrols
from py_api_wbgeo.nodesapi import AnnotatedScriptType, wbgeo_component, wbgeo_type
from py_api_wbgeo.smartcontrols import (
    ASmartControl, CtrlGroup, CtrlIf, CtrlLabel, CtrlSelect, SmartInput,
    SmartInputFormData,
)
from core import workbench_palette as palette
from core.meshing_components.explicit.unstructured.mesh_data import (
    build_point_sets, classify_boundary_nodes,
)
from core.meshing_components.implicit.octree_informed import (
    create_octree_informed_structured_mesh,
)
from core.meshing_components.pre_checks import pre_check_octree_grid
from core.object_components import MeshResults, MeshType, StructuralModelResults, StructuralFrame
from core.structural_modeling_components.structural_objects.grids.grid_classes import (
    OctreeGrid, OctreeCells,
)


class OctreeElementType(StrEnum):
    """Meshing method selected independently of the returned MeshType."""

    HEX = "hex"
    TET = "tet"
    MIX = "mix"
    INFORMED = "informed"


OctreeElementTypeInput = Annotated[
    OctreeElementType,
    AnnotatedScriptType(
        name="OctreeElementType",
        identifier="OctreeElementType",
        controlled="Select|hex|tet|mix|informed",
        color=palette.PARAMETER,
    ),
]

# Each group consists of its topology, element connectivity and original
# octree parent index; the latter is essential to preserving geological units.
MeshGroup = tuple[str, npt.NDArray[np.int64], npt.NDArray[np.int64]]
MeshGroups = list[MeshGroup]
CellConnectivity = Iterable[tuple[str, npt.ArrayLike]]
LatticePoint = Sequence[float]
LeafKey = tuple[int, int, int, int]
WorkingLeaves = dict[LeafKey, int]

_LOG = logging.getLogger(__name__)
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_WIDTH = {"hexahedron": 8, "tetra": 4, "pyramid": 5}

# Meshio face connectivity: used by both conformity and angle checks.
_CELL_FACES = {
    "tetra": ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)),
    "pyramid": ((0, 1, 2, 3), (0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0)),
    "hexahedron": ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2),
                   (2, 6, 7, 3), (3, 7, 4, 0)),
}
_BALANCE_DIRECTIONS = tuple(v for v in product((-1, 0, 1), repeat=3)
                            if v != (0, 0, 0))


def _mid(a: LatticePoint, b: LatticePoint) -> tuple[float, ...]:
    return tuple((x + y) * 0.5 for x, y in zip(a, b))


def _line(a: LatticePoint, b: LatticePoint) -> tuple[int, tuple[float, ...]]:
    axis = next(k for k in range(3) if a[k] != b[k])
    return axis, tuple(a[k] for k in range(3) if k != axis)


def _leaf_geometry(
    grid: OctreeGrid, cells: OctreeCells | SimpleNamespace
) -> tuple[list[list[int]], list[list[int]], list[int], list[int]]:
    levels = np.asarray(cells.level, dtype=np.int64)
    ijk = np.asarray(cells.ijk, dtype=np.int64)
    if (levels.ndim != 1 or not len(levels) or ijk.shape != (len(levels), 3)
            or np.any(levels < 0) or np.any(levels > grid.max_level)):
        raise ValueError("Invalid octree leaves")
    sizes = 2 ** (grid.max_level - levels)
    lo = ijk * sizes[:, None]
    hi = lo + sizes[:, None]
    resolution = np.asarray(grid.finest_resolution, dtype=np.int64)
    if np.any(lo < 0) or np.any(hi > resolution):
        raise ValueError("Octree leaves outside grid")
    if sum(int(s)**3 for s in sizes) != int(np.prod(resolution, dtype=object)):
        raise ValueError("Octree leaves do not cover grid volume")
    keys = {(int(s), *map(int, a)) for s, a in zip(sizes, lo)}
    if len(keys) != len(lo):
        raise ValueError("Duplicate octree leaves")
    for s, *a in keys:
        t = 2*s
        while t <= 2**grid.max_level:
            if (t, *(v//t*t for v in a)) in keys:
                raise ValueError("Overlapping octree leaves")
            t *= 2
    return lo.tolist(), hi.tolist(), sizes.tolist(), resolution.tolist()


def _face_tiles(
    lo: list[list[int]], hi: list[list[int]], sizes: list[int],
    resolution: list[int], max_level: int,
) -> tuple[list[tuple[int, list[tuple[int, ...]], tuple[tuple[int, bool], ...]]], list[bool]]:
    """Match opposite dyadic faces, then include every edge junction.

    A tile is an actual face overlap, not a resampling to the finest grid.
    The same polygon (and later same subdivision) is used by both owners.
    """
    planes = defaultdict(lambda: [[], []])
    for i, (a, b) in enumerate(zip(lo, hi)):
        for d in range(3):
            u, v = (d+1)%3, (d+2)%3
            rect = (i, a[u], b[u], a[v], b[v])
            planes[d, a[d]][0].append(rect)
            planes[d, b[d]][1].append(rect)

    tiles = []
    lines = defaultdict(set)
    coverage = defaultdict(int)

    def tile(
        d: int, p: int, a: int, b: int, c: int, e: int,
        owners: tuple[tuple[int, bool], ...],
    ) -> None:
        corners = []
        for x, y in ((a, c), (b, c), (b, e), (a, e)):
            pt = [0, 0, 0]
            pt[d], pt[(d+1)%3], pt[(d+2)%3] = p, x, y
            corners.append(tuple(pt))
        tiles.append((d, corners, owners))
        for i, _ in owners:
            coverage[i, d, p] += (b-a)*(e-c)
        for x, y in zip(corners, corners[1:]+corners[:1]):
            key = _line(x, y)
            lines[key].update((x[key[0]], y[key[0]]))

    for (d, p), (minus, plus) in planes.items():
        if p == 0 or p == resolution[d]:
            for i, a, b, c, e in minus+plus:
                tile(d, p, a, b, c, e, ((i, p == 0),))
            continue
        for side, other, inward in ((minus, plus, True), (plus, minus, False)):
            lookup = {(a, c, b-a): i for i, a, b, c, e in other}
            for i, a, b, c, e in side:
                s = t = b-a
                while t <= 2**max_level:
                    hit = lookup.get((a//t*t, c//t*t, t))
                    if hit is not None:
                        if t > s or inward:
                            tile(d, p, a, b, c, e, ((i, inward), (hit, not inward)))
                        break
                    t *= 2

    for i, (a, b, s) in enumerate(zip(lo, hi, sizes)):
        for d in range(3):
            for p in (a[d], b[d]):
                if coverage[i, d, p] != s*s:
                    raise ValueError("Incomplete or overlapping octree face coverage")

    lines = {k: sorted(v) for k, v in lines.items()}
    polygons = []
    counts = [0]*len(lo)
    regular = [True]*len(lo)
    for d, corners, owners in tiles:
        polygon = []
        for x, y in zip(corners, corners[1:]+corners[:1]):
            key = _line(x, y)
            axis = key[0]
            vals = lines[key]
            vals = vals[bisect_left(vals, min(x[axis], y[axis])):
                        bisect_right(vals, max(x[axis], y[axis]))]
            if x[axis] > y[axis]:
                vals = vals[::-1]
            for val in vals[:-1]:
                p = list(x)
                p[axis] = val
                polygon.append(tuple(p))
        polygons.append((d, polygon, owners))
        for i, _ in owners:
            counts[i] += 1
            if len(polygon) != 4:
                regular[i] = False
    regular = [r and n == 6 for r, n in zip(regular, counts)]
    return polygons, regular


def _quality_triangles(poly: list[LatticePoint]) -> list[tuple[LatticePoint, ...]]:
    """Split a regular square diagonally or use a centre fan at hanging edges.

    After 2:1 full-neighbour balance, boundary segments are at least half the
    tile side. A centre fan avoids the long thin ear-cut triangles.
    """
    if len(poly) == 4:
        # Match the diagonal of the regular six-tetra cube template.
        return [(poly[0], poly[1], poly[2]), (poly[0], poly[2], poly[3])]
    center = tuple((min(p[k] for p in poly) + max(p[k] for p in poly)) * 0.5
                   for k in range(3))
    return [(p, q, center) for p, q in zip(poly, poly[1:]+poly[:1])]


def _cell_limit(max_cells: int) -> int:
    if isinstance(max_cells, bool) or int(max_cells) != max_cells or max_cells <= 0:
        raise ValueError("max_cells must be a positive integer")
    return int(max_cells)


def limit_cartesian_hex_aspect_ratio(
    edges: Sequence[npt.ArrayLike],
    max_aspect_ratio: float | None = None,
    max_cells: int = 2_000_000,
    axis_scale: npt.ArrayLike | None = None,
) -> list[npt.NDArray[np.float64]]:
    """Refine tensor-product intervals without moving any original edge.

    The physical longest/shortest edge ratio of every rectangular hex is
    bounded by max_aspect_ratio. Additional whole-axis cuts preserve face
    conformity. axis_scale converts lattice coordinates into physical
    lengths; omit it for already physical coordinates.
    """
    max_cells = _cell_limit(max_cells)
    original = [np.asarray(e, dtype=float) for e in edges]
    scale = np.ones(3) if axis_scale is None else np.asarray(axis_scale, dtype=float)
    if len(original) != 3 or scale.shape != (3,) or np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Expected three coordinate axes with positive physical scales")
    widths = [np.diff(e) * scale[d] for d, e in enumerate(original)]
    if any(len(w) == 0 or np.any(~np.isfinite(w)) or np.any(w <= 0) for w in widths):
        raise ValueError("Hex axis edges must be finite and strictly increasing")

    def cell_count(counts: Iterable[int]) -> int:
        total = 1
        for n in counts:
            total *= int(n)
        if total > max_cells:
            raise ValueError(
                f"Hex aspect-ratio refinement needs {total:,} cells, "
                f"exceeding max_cells={max_cells:,}; increase the ratio or cell limit."
            )
        return total

    def ratio(ws: Sequence[np.ndarray]) -> float:
        # A tensor grid contains all combinations of one interval per axis.
        return max(float(ws[i].max() / ws[j].min())
                   for i in range(3) for j in range(3) if i != j)

    cell_count([len(w) for w in widths])
    if max_aspect_ratio is None:
        return original
    if isinstance(max_aspect_ratio, (bool, np.bool_)):
        raise ValueError("max_aspect_ratio must be a finite number >= 1 or None")
    limit = float(max_aspect_ratio)
    if not np.isfinite(limit) or limit < 1:
        raise ValueError("max_aspect_ratio must be a finite number >= 1 or None")
    if ratio(widths) <= limit * (1 + 1e-12):
        return original

    # Seek a common physical interval [target, limit * target]. Each
    # original interval is divided uniformly into the fewest pieces that
    # fit that range. Reduce target only when the requested bound is so
    # tight that the integer number of subdivisions is otherwise infeasible.
    target = min(float(w.min()) for w in widths)
    for _ in range(64):
        lower = [np.maximum(1, np.ceil(w / (limit * target) - 1e-12)) for w in widths]
        if any(np.any(~np.isfinite(n)) or np.any(n > max_cells) for n in lower):
            raise ValueError("Hex aspect-ratio refinement exceeds max_cells")
        counts = [n.astype(np.int64) for n in lower]
        cell_count([sum(map(int, n)) for n in counts])
        if all(np.all(w / n >= target * (1 - 1e-12)) for w, n in zip(widths, counts)):
            break
        target *= 0.5
    else:
        raise ValueError("Requested hex aspect ratio is infeasible within the refinement limit")

    refined = []
    for e, counts_d in zip(original, counts):
        # Copy original left/right endpoints exactly; original geological
        # cuts remain present even when non-integer subdivisions are needed.
        pieces = [np.linspace(a, b, int(n) + 1)[:-1]
                  for a, b, n in zip(e[:-1], e[1:], counts_d)]
        refined.append(np.concatenate([*pieces, e[-1:]]))
    achieved = ratio([np.diff(e) * scale[d] for d, e in enumerate(refined)])
    if not np.isfinite(achieved) or achieved > limit * (1 + 1e-10):
        raise ValueError(f"Hex aspect ratio {achieved:.6g} exceeds requested {limit:.6g}")
    _LOG.info("Hex aspect ratio limited to %.6g (requested %.6g)", achieved, limit)
    return refined



def cartesian_hex_elements(
    grid: OctreeGrid, cells: OctreeCells, max_cells: int = 2_000_000,
    max_aspect_ratio: float | None = None,
) -> tuple[np.ndarray, MeshGroups]:
    """Axis-aligned conforming closure of the octree, with rectangular hexes.

    Every original leaf boundary coordinate is included in its global axis
    spacing list. Propagating cuts through neighbouring cells eliminates
    all hanging faces and edges. This is the coarsest Cartesian tensor grid
    containing every original axis-aligned leaf boundary, not a local
    nonrectangular transition mesh. It may approach the finest regular grid.
    Every output cell is contained in exactly one original octree leaf.
    If max_aspect_ratio is supplied, additional axis cuts enforce the
    longest/shortest physical edge ratio without moving original cuts.
    """
    max_cells=_cell_limit(max_cells)
    lo, hi, sizes, _=_leaf_geometry(grid, cells)
    edges=[np.asarray(sorted({a[d] for a in lo} | {b[d] for b in hi}),
                      dtype=np.int64) for d in range(3)]
    edges = limit_cartesian_hex_aspect_ratio(
        edges, max_aspect_ratio, max_cells, axis_scale=grid.finest_spacing,
    )
    nx, ny, nz=(len(e)-1 for e in edges)
    total=nx*ny*nz
    if total > max_cells:
        raise ValueError(f"Conforming Cartesian mesh needs {total:,} hexahedra, "
                         f"exceeding max_cells={max_cells:,}")
    # Additional cuts can be fractional lattice coordinates. Do not cast
    # them to integers: that would alias cuts and corrupt parent membership.
    cuts=[{value:i for i, value in enumerate(e)} for e in edges]
    owner=np.full((nx, ny, nz), -1, dtype=np.int64)
    for i, (a, b) in enumerate(zip(lo, hi)):
        sub=tuple(slice(cuts[d][a[d]], cuts[d][b[d]]) for d in range(3))
        owner[sub]=i
    if np.any(owner < 0):
        raise ValueError("Cartesian closure does not cover the octree domain")
    x, y, z=np.meshgrid(*edges, indexing="ij")
    nodes=np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(float)
    nodes=np.asarray(grid.origin)+nodes*np.asarray(grid.finest_spacing)
    del x, y, z
    indices=np.arange((nx+1)*(ny+1)*(nz+1), dtype=np.int64).reshape(nx+1, ny+1, nz+1)
    conn=np.column_stack([indices[:-1, :-1, :-1].ravel(), indices[1:, :-1, :-1].ravel(),
        indices[1:, 1:, :-1].ravel(), indices[:-1, 1:, :-1].ravel(),
        indices[:-1, :-1, 1:].ravel(), indices[1:, :-1, 1:].ravel(),
        indices[1:, 1:, 1:].ravel(), indices[:-1, 1:, 1:].ravel()])
    _LOG.info("Cartesian all-hex: %d x %d x %d cells", nx, ny, nz)
    return nodes, [("hexahedron", conn, owner.ravel())]


def _split_working_leaves(
    leaves: WorkingLeaves, selected: set[LeafKey], max_cells: int
) -> None:
    """Split original or temporary leaves, keeping their original parent."""
    if len(leaves)+7*len(selected) > max_cells:
        raise ValueError("Octree quality refinement exceeds max_cells")
    for key in sorted(selected):
        s, x, y, z=key
        if s <= 1:
            raise ValueError("Cannot refine beyond original finest octree level")
        parent=leaves.pop(key)
        h=s//2
        for i, j, k in product((0, 1), repeat=3):
            leaves[h, x+i*h, y+j*h, z+k*h]=parent


def _unbalanced_leaves(
    leaves: WorkingLeaves, resolution: list[int], max_size: int
) -> set[LeafKey]:
    """Find coarse leaves more than one level above any touching leaf.

    Small grids use a temporary finest-lattice owner map; sparse ancestor
    lookups are used for larger grids. No structural interpolation is done.
    Both paths include faces, edges and corners (26-neighbour balance).
    """
    keys=list(leaves)
    if max_size < 4:
        return set()
    if int(np.prod(resolution, dtype=object)) <= 4_000_000:
        owner=np.empty(resolution, dtype=np.int32)
        levels=np.empty(len(keys), dtype=np.int16)
        for i, (s, x, y, z) in enumerate(keys):
            owner[x:x+s, y:y+s, z:z+s]=i
            levels[i]=s.bit_length()-1
        marked=np.zeros(len(keys), dtype=bool)
        for delta in _BALANCE_DIRECTIONS:
            # One orientation per opposite pair suffices.
            if next(v for v in delta if v) != 1:
                continue
            a=tuple(slice(0, -1) if d == 1 else slice(1, None) if d == -1 else slice(None)
                    for d in delta)
            b=tuple(slice(1, None) if d == 1 else slice(0, -1) if d == -1 else slice(None)
                    for d in delta)
            left, right=owner[a], owner[b]
            diff=levels[left]-levels[right]
            marked[left[diff > 1]]=True
            marked[right[diff < -1]]=True
        return {keys[i] for i in np.flatnonzero(marked)}

    marked=set()
    for s, x, y, z in keys:
        if s*4 > max_size:
            continue
        a=(x, y, z)
        choices=tuple((v-1, v+s//2, v+s) for v in a)
        for delta in _BALANCE_DIRECTIONS:
            point=tuple(choices[k][delta[k]+1] for k in range(3))
            if any(p < 0 or p >= resolution[k] for k, p in enumerate(point)):
                continue
            t=4*s
            while t <= max_size:
                hit=(t, *(p//t*t for p in point))
                if hit in leaves:
                    marked.add(hit)
                    break
                t *= 2
    return marked


def _balance_working_leaves(
    leaves: WorkingLeaves, resolution: list[int], max_size: int, max_cells: int
) -> int:
    """2:1 face/edge/corner balancing, only on the temporary mesh geometry."""
    added=0
    while True:
        bad=_unbalanced_leaves(leaves, resolution, max_size)
        if not bad:
            return added
        _split_working_leaves(leaves, bad, max_cells)
        added += 7*len(bad)


def _working_cells(
    leaves: WorkingLeaves, max_level: int
) -> tuple[SimpleNamespace, list[LeafKey], npt.NDArray[np.int64]]:
    keys=sorted(leaves)
    level=np.asarray([max_level-(s.bit_length()-1) for s, *_ in keys],
                     dtype=np.int64)
    ijk=np.asarray([(x//s, y//s, z//s) for s, x, y, z in keys], dtype=np.int64)
    parents=np.asarray([leaves[k] for k in keys], dtype=np.int64)
    return SimpleNamespace(level=level, ijk=ijk), keys, parents


def _mesh_balanced_leaves(
    grid: OctreeGrid, cells: OctreeCells | SimpleNamespace, mode: str, max_cells: int
) -> tuple[np.ndarray, MeshGroups]:
    """Mesh working octree leaves using conforming tetra or mixed templates.

    Called after 2:1 balancing. Unaffected leaves give one hex (mixed) or
    six tetrahedra (tetra). Affected leaves are filled from their centre to
    shared face tiles, using pyramids on intact quads in mixed mode and
    tetrahedra on triangulated tiles in both modes.
    """
    if mode not in ("mixed", "tetra"):
        raise ValueError("Meshing mode must be mixed or tetra")

    lo, hi, sizes, resolution = _leaf_geometry(grid, cells)
    polygons, regular = _face_tiles(lo, hi, sizes, resolution, grid.max_level)
    transition = [not r for r in regular]

    points, ids = [], {}
    conn = defaultdict(list)
    parents = defaultdict(list)
    generated = 0

    def node(p: LatticePoint) -> int:
        key = tuple(p)
        if key not in ids:
            ids[key] = len(points)
            points.append(key)
        return ids[key]

    def emit(kind: str, p: Sequence[LatticePoint], i: int) -> None:
        nonlocal generated
        generated += 1
        if generated > max_cells:
            raise ValueError("Octree mesh exceeds max_cells; raise max_cells to continue")
        conn[kind].append([node(q) for q in p])
        parents[kind].append(i)

    _LOG.info("Octree %s: %d leaves (%d conforming transition leaves)",
              mode, len(lo), sum(transition))
    centers = [_mid(a, b) for a, b in zip(lo, hi)]

    # Unchanged templates for regular leaves.
    for i, (a, b) in enumerate(zip(lo, hi)):
        if transition[i]:
            continue
        if mode == "mixed":
            corners = [tuple(b[k] if bit[k] else a[k] for k in range(3))
                       for bit in _CORNERS]
            emit("hexahedron", corners, i)
        else:
            # Freudenthal decomposition; positive orientation of each tetra.
            for p in permutations(range(3)):
                q = list(a)
                q[p[0]] = b[p[0]]
                u = tuple(q)
                q[p[1]] = b[p[1]]
                v = tuple(q)
                if sum(p[j] > p[k] for j in range(3) for k in range(j+1, 3)) % 2:
                    u, v = v, u
                emit("tetra", [a, u, v, b], i)

    # Every shared tile is subdivided once; both owners use the same nodes.
    for _, polygon, owners in polygons:
        active = [(i, inward) for i, inward in owners if transition[i]]
        if not active:
            continue
        if mode == "tetra" or len(polygon) > 4:
            faces = _quality_triangles(polygon)
        else:
            faces = [tuple(polygon)]
        for f in faces:
            for i, inward in active:
                base = list(f if inward else f[::-1])
                emit("tetra" if len(base) == 3 else "pyramid",
                     base + [centers[i]], i)

    groups = [
        (kind, np.asarray(conn[kind], dtype=np.int64).reshape(-1, _WIDTH[kind]),
         np.asarray(parents[kind], dtype=np.int64))
        for kind in _WIDTH if conn[kind]
    ]
    _LOG.info("Octree %s: %s", mode,
              ", ".join(f"{kind}={len(c)}" for kind, c, _ in groups))
    return (np.asarray(grid.origin) + np.asarray(points) * np.asarray(grid.finest_spacing),
            groups)


def _acute_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from 0 or 180 degrees, treating a degenerate angle as zero."""
    scale=np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
    result=np.ones(len(a), dtype=float)
    np.divide(np.abs(np.einsum("ij,ij->i", a, b)), scale, out=result, where=scale > 0)
    return np.degrees(np.arccos(np.clip(result, 0.0, 1.0)))


def element_min_angles(
    nodes: npt.ArrayLike, kind: str, connectivity: npt.ArrayLike, batch_size: int = 65536,
) -> np.ndarray:
    """Per-element minimum angle margin (degrees) for planar-faced cells.

    Measures BOTH face-corner angles and edge dihedral angles, taking
    min(angle, 180-angle), so nearly flat as well as very acute angles are
    detected. Applies to the planar tetra/pyramid/hex templates here.
    Does not replace Jacobian or solver-specific quality checks.
    """
    if kind not in _CELL_FACES:
        raise ValueError(f"Unsupported angle-quality element type: {kind}")
    nodes=np.asarray(nodes, dtype=float)
    conn=np.asarray(connectivity, dtype=np.int64)
    if conn.ndim != 2 or conn.shape[1] != _WIDTH[kind]:
        raise ValueError(f"Invalid {kind} connectivity")
    faces=_CELL_FACES[kind]
    neighbours=[(i, j) for i in range(len(faces)) for j in range(i)
                if len(set(faces[i]) & set(faces[j])) == 2]
    result=np.empty(len(conn), dtype=float)
    for start in range(0, len(conn), batch_size):
        points=nodes[conn[start:start+batch_size]]
        quality=np.full(len(points), 90.0)
        normals=[]
        for f in faces:
            for j, k in enumerate(f):
                a=points[:, f[j-1]]-points[:, k]
                b=points[:, f[(j+1)%len(f)]]-points[:, k]
                np.minimum(quality, _acute_angle(a, b), out=quality)
            normals.append(np.cross(points[:, f[1]]-points[:, f[0]],
                                    points[:, f[2]]-points[:, f[0]]))
        for i, j in neighbours:
            np.minimum(quality, _acute_angle(normals[i], normals[j]), out=quality)
        result[start:start+len(points)]=quality
    return result


def quality_leaf_elements(
    grid: OctreeGrid, cells: OctreeCells, mode: str, min_angle_degrees: float = 20.0,
    max_cells: int = 2_000_000,
) -> tuple[np.ndarray, MeshGroups]:
    """Conforming adaptive tetra or mixed mesh with an explicit angle floor.

    First enforce 2:1 balance in all touching directions on a temporary
    copy of the leaf geometry. Mesh regular cubes with six tetrahedra
    or one hex; use local centre-fan transition templates. Refine the
    parents of any under-threshold elements and balance again until the
    floor is met. Every element inherits its ORIGINAL structural leaf.
    Raises rather than returning a below-threshold mesh if limits are met.
    """
    if mode not in ("tetra", "mixed"):
        raise ValueError("quality mode must be tetra or mixed")
    max_cells=_cell_limit(max_cells)
    threshold=float(min_angle_degrees)
    if not np.isfinite(threshold) or not 0 < threshold < 90:
        raise ValueError("min_angle_degrees must be between 0 and 90")
    lo, hi, sizes, resolution=_leaf_geometry(grid, cells)
    leaves={(s, *a):i for i, (s, a) in enumerate(zip(sizes, lo))}
    if len(leaves) > max_cells:
        raise ValueError("Original octree exceeds max_cells")
    for iteration in range(32):
        added=_balance_working_leaves(leaves, resolution, 2**grid.max_level, max_cells)
        work, keys, original=_working_cells(leaves, grid.max_level)
        _LOG.info("Quality %s pass %d: %d working leaves (%d added by balancing)",
                  mode, iteration+1, len(keys), added)
        nodes, groups=_mesh_balanced_leaves(grid, work, mode, max_cells)
        bad=set()
        actual=90.0
        for kind, conn, parents in groups:
            angles=element_min_angles(nodes, kind, conn)
            if len(angles):
                actual=min(actual, float(angles.min()))
                bad.update(int(i) for i in np.unique(parents[angles < threshold-1e-8]))
        if not bad:
            _LOG.info("Quality %s: minimum angle margin %.3f degrees", mode, actual)
            return nodes, [(k, a, original[p]) for k, a, p in groups]
        # If a failing fine leaf cannot be split, a coarser neighbour could
        # only affect it through its boundary tiling. Under 2:1 balancing
        # such fine templates already have regular boundary polygons.
        # Report the achieved angle rather than silently relaxing the floor.
        splittable={keys[i] for i in bad if keys[i][0] > 1}
        if len(splittable) != len(bad):
            raise ValueError(f"Minimum angle {actual:.2f} degrees is below "
                             f"the requested {threshold:.2f} degrees at the "
                             "finest octree level. Try a lower angle threshold "
                             "or adjust the grid aspect ratio.")
        del nodes, groups
        _split_working_leaves(leaves, splittable, max_cells)
    raise ValueError("Mesh quality refinement did not converge within 32 passes")



def group_elements_by_lithology(
    groups: MeshGroups, lithology: npt.ArrayLike
) -> list[tuple[int, str, np.ndarray, np.ndarray]]:
    """Organize mesh elements by original structural layer, then topology.

    Every element inherits the lithology of its existing original octree
    parent. The numerical mesh is not regenerated or reclassified by spatial
    interpolation. Each layer may contain multiple topology-specific groups,
    because a meshio/Exodus cell block requires one connectivity width.
    """
    lithology = np.asarray(lithology)
    if lithology.ndim != 1 or not np.issubdtype(lithology.dtype, np.integer):
        raise ValueError("Original octree lithology must contain integer IDs")

    by_layer = defaultdict(list)
    for kind, connectivity, parents in groups:
        conn = np.asarray(connectivity)
        parent_ids = np.asarray(parents)
        if kind not in _WIDTH or conn.ndim != 2 or conn.shape[1] != _WIDTH[kind]:
            raise ValueError(f"Invalid {kind} connectivity")
        if (parent_ids.shape != (len(conn),)
                or not np.issubdtype(parent_ids.dtype, np.integer)
                or np.any(parent_ids < 0)
                or np.any(parent_ids >= len(lithology))):
            raise ValueError("Element parents must identify valid original octree leaves")

        labels = lithology[parent_ids]
        for label in np.unique(labels):
            mask = labels == label
            by_layer[int(label)].append((kind, conn[mask], parent_ids[mask]))

    if not by_layer:
        raise ValueError("No mesh elements available to group by lithology")
    return [(label, kind, conn, parent_ids)
            for label, blocks in sorted(by_layer.items())
            for kind, conn, parent_ids in blocks]



def check_face_conformity(
    nodes: npt.ArrayLike, cell_blocks: CellConnectivity
) -> tuple[int, int]:
    """Check a mesh on a rectangular domain for unmatched internal faces.

    cell_blocks: iterable of (meshio cell type, connectivity array).
    A conforming internal face has exactly two owners with the same node IDs.
    One-owner faces are permitted only on the domain's exterior planes.
    Returns (number of matched interior faces, number of exterior faces).
    Raises ValueError for unmatched internal or nonmanifold faces.
    """
    nodes=np.asarray(nodes, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes):
        raise ValueError("Invalid nodes for face conformity check")
    low, high=nodes.min(axis=0), nodes.max(axis=0)
    tol=np.maximum(high-low, 1.0)*1e-10
    rows=defaultdict(list)
    for kind, conn in cell_blocks:
        if kind not in _CELL_FACES:
            raise ValueError(f"Unsupported cell type for conformity check: {kind}")
        conn=np.asarray(conn, dtype=np.int64)
        if conn.ndim != 2 or conn.shape[1] != _WIDTH[kind]:
            raise ValueError(f"Invalid {kind} connectivity")
        if np.any(conn < 0) or np.any(conn >= len(nodes)):
            raise ValueError(f"Invalid node index in {kind} connectivity")
        for f in _CELL_FACES[kind]:
            rows[len(f)].append(np.sort(conn[:, f], axis=1))
    if not rows:
        raise ValueError("Cannot check an empty mesh")
    matched=exterior=0
    for chunks in rows.values():
        unique, counts=np.unique(np.concatenate(chunks, axis=0), axis=0, return_counts=True)
        if np.any(counts > 2):
            raise ValueError(f"Nonmanifold mesh: {np.count_nonzero(counts > 2)} faces have more than two owners")
        singles=unique[counts == 1]
        xyz=nodes[singles]
        boundary=np.any(np.all(np.abs(xyz-low) <= tol, axis=1) |
                        np.all(np.abs(xyz-high) <= tol, axis=1), axis=1)
        if np.any(~boundary):
            bad=xyz[np.flatnonzero(~boundary)[0]].mean(axis=0)
            raise ValueError(f"Nonconforming mesh: {np.count_nonzero(~boundary)} unmatched "
                             f"internal faces (example centre {bad.tolist()})")
        matched += int(np.count_nonzero(counts == 2))
        exterior += len(singles)
    return matched, exterior


def mesh_minimum_angle(nodes: npt.ArrayLike, cell_blocks: CellConnectivity) -> dict[str, float]:
    """Minimum face/dihedral angle margin per cell type, in degrees."""
    minimum={}
    for kind, conn in cell_blocks:
        angles=element_min_angles(nodes, kind, conn)
        if len(angles):
            minimum[kind]=min(minimum.get(kind, 90.0), float(angles.min()))
    return minimum



def mesh_maximum_hex_aspect_ratio(
    nodes: npt.ArrayLike, cell_blocks: CellConnectivity, batch_size: int = 65536
) -> float | None:
    """Return max longest/shortest physical edge ratio, or None without hexes."""
    nodes = np.asarray(nodes, dtype=float)
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7))
    maximum = None
    for kind, conn in cell_blocks:
        if kind != "hexahedron":
            continue
        conn = np.asarray(conn, dtype=np.int64)
        for start in range(0, len(conn), batch_size):
            p = nodes[conn[start:start+batch_size]]
            length = np.column_stack([np.linalg.norm(p[:, a]-p[:, b], axis=1)
                                      for a, b in edges])
            if np.any(~np.isfinite(length)) or np.any(length <= 0):
                raise ValueError("Hexahedral mesh contains invalid edge lengths")
            r = float(np.max(length.max(axis=1)/length.min(axis=1)))
            maximum = r if maximum is None else max(maximum, r)
    return maximum


# WBGeo component and conversion to MeshResults.


def _leaf_mesh_result(
    frame: StructuralFrame, nodes: np.ndarray, groups: MeshGroups,
    include_geological_layer: bool = False,
) -> MeshResults:
    """Assign the original leaf IDs, grouping by lithology before topology."""
    grid = frame.grid
    lith = np.asarray(frame.lith_block, dtype=np.int64)
    if lith.shape != (len(frame.cells.level),):
        raise ValueError("Lithology must align with octree leaves")

    # Preserve the structural-model lithology, even when a leaf was refined
    # or decomposed during hanging-node closure. Different cell topologies
    # remain separate physical blocks, but those of a layer are adjacent.
    grouped = group_elements_by_lithology(groups, lith)
    layer_numbers = {label: i for i, label in enumerate(
        sorted({label for label, _, _, _ in grouped}), start=1)}
    blocks, block_ids, geological_layers = [], [], []
    for label, kind, connectivity, _ in grouped:
        blocks.append(meshio.CellBlock(kind, connectivity))
        block_ids.append(np.full(len(connectivity), label, dtype=np.int64))
        if include_geological_layer:
            geological_layers.append(np.full(
                len(connectivity), layer_numbers[label], dtype=np.int64,
            ))

    cell_data = {"block_id": block_ids}
    if include_geological_layer:
        # One logical geological value per layer, independent of topology.
        # This matches the geological layer numbering in Exodus.
        cell_data["geological_layer"] = geological_layers

    point_sets = build_point_sets(classify_boundary_nodes(nodes, np.asarray(grid.extent)), len(nodes))
    return MeshResults(nodes=nodes, elements=blocks, cell_data=cell_data,
                       point_sets=point_sets, mesh_type=MeshType.OCTREE)


def create_octree_mesh(
        geomodel_result: StructuralModelResults,
        mesh_type: OctreeElementTypeInput = OctreeElementType.HEX,
        min_angle_degrees: float = 25.0,
        max_cells: int = 2_000_000,
        max_aspect_ratio: float | None = None,
        n_cells_x: int = 0,
        n_cells_y: int = 0,
        n_cells_z: int = 0,
        alpha: float = 0.7,
        max_growth: float = 1.3,
) -> MeshResults:
    """Create a direct conforming octree mesh or an octree-informed mesh.

    Args:
        geomodel_result: A computed structural model on an OctreeGrid.
        mesh_type: Element shape flag (distinct from the returned MeshType).
            "hex" for rectangular Cartesian hexahedra, "mix" for
            regular hexahedra with local tetrahedral/pyramidal transitions,
            "tet" for a pure unstructured tetrahedral mesh, or "informed"
            for the original size-controlled rectilinear mesh.
        min_angle_degrees: Minimum face/dihedral angle margin from 0 or
            180 degrees for "mix" and "tet". Has no effect on "hex",
            whose elements have 90-degree face and dihedral angles.
        max_cells: Maximum generated element count and working leaf count
            for direct meshes. Not used by the informed mesh.
        max_aspect_ratio: Optional maximum physical longest/shortest edge ratio
            for "hex" (>= 1). Additional axis cuts preserve original leaf
            boundaries. Used only by "hex".
        n_cells_x: Informed mesh cells along x; 0 selects half the finest
            octree resolution.
        n_cells_y: Informed mesh cells along y.
        n_cells_z: Informed mesh cells along z.
        alpha: Informed mesh interface-density weight, in [0, 1].
        max_growth: Informed mesh maximum neighbouring cell size ratio (>= 1).

    Returns:
        For direct meshes, MeshResults with mesh_type MeshType.OCTREE, preserving original
        octree lithology IDs and boundary point sets. Mixed blocks are organized by lithology then topology
        and carry a shared geological_layer value for each geological unit.
        All three modes resolve hanging nodes and retain the resolved
        geological interfaces. Unlike the independently sized octree-informed
        mesh, they preserve leaf boundaries rather than sampling lithology at
        new cell centres. The informed mode returns MeshType.OCTREE_INFORMED
        without changing the original informed mesher. Like other implicit meshers,
        the four approaches do not produce
        explicit 2D fault elements or engineering objects.

    Raises:
        ValueError: Invalid flag, structural model, geometry, angle floor
            or cell limit.
    """
    if mesh_type not in tuple(OctreeElementType):
        raise ValueError(
            f"mesh_type must be 'hex', 'mix', 'tet' or 'informed', got {mesh_type!r}."
        )
    if mesh_type == OctreeElementType.INFORMED:
        return create_octree_informed_structured_mesh(
            geomodel_result=geomodel_result,
            n_cells_x=n_cells_x,
            n_cells_y=n_cells_y,
            n_cells_z=n_cells_z,
            alpha=alpha,
            max_growth=max_growth,
        )
    pre_check_octree_grid(geomodel_result)
    frame = geomodel_result.structural_frame
    if mesh_type == "hex":
        nodes, groups = cartesian_hex_elements(
            frame.grid, frame.cells, max_cells=max_cells,
            max_aspect_ratio=max_aspect_ratio,
        )
    else:
        mode = "mixed" if mesh_type == "mix" else "tetra"
        nodes, groups = quality_leaf_elements(
            frame.grid, frame.cells, mode,
            min_angle_degrees=min_angle_degrees, max_cells=max_cells,
        )
    return _leaf_mesh_result(
        frame, nodes, groups, include_geological_layer=(mesh_type == "mix"),
    )



# Workbench smart input: keep the script-facing mesher above independent of
# the form, and register just one public component.


class OctreeHexOptions(BaseModel):
    max_cells: int = 2_000_000
    # A numeric form field avoids an optional-float control; zero means None.
    max_aspect_ratio: float = 0.0


class OctreeTetMixOptions(BaseModel):
    min_angle_degrees: float = 25.0
    max_cells: int = 2_000_000


class OctreeInformedOptions(BaseModel):
    n_cells_x: int = 0
    n_cells_y: int = 0
    n_cells_z: int = 0
    alpha: float = 0.7
    max_growth: float = 1.3


class OctreeMeshOptionsRoot(BaseModel):
    mesh_type: OctreeElementType = OctreeElementType.HEX
    hex: OctreeHexOptions = Field(default_factory=OctreeHexOptions)
    tet: OctreeTetMixOptions = Field(default_factory=OctreeTetMixOptions)
    mix: OctreeTetMixOptions = Field(default_factory=OctreeTetMixOptions)
    informed: OctreeInformedOptions = Field(default_factory=OctreeInformedOptions)

    def mesh_parameters(self) -> dict[str, int | float | None]:
        """Pass only the selected method's parameters to the Python mesher."""
        parameters = getattr(self, self.mesh_type.value).model_dump()
        if self.mesh_type == OctreeElementType.HEX:
            if parameters["max_aspect_ratio"] == 0:
                parameters["max_aspect_ratio"] = None
        return parameters


@wbgeo_type(
    name="OctreeMeshOptions", color=palette.PARAMETER,
    identifier="wbgeo::OctreeMeshOptions",
)
class OctreeMeshOptions(BaseModel):
    root: OctreeMeshOptionsRoot = Field(default_factory=OctreeMeshOptionsRoot)


@wbgeo_component(
    identifier="wbgeo:__internal__octree_mesh_smart_options",
    title="octree_mesh_smart_options",
)
def octree_mesh_smart_options(
    geomodel_result: StructuralModelResults,
) -> CtrlGroup:
    """(Internal) form builder; only the selected method's controls are shown."""
    defaults = OctreeMeshOptionsRoot()
    methods = [
        (OctreeElementType.HEX, OctreeHexOptions, defaults.hex,
         [CtrlLabel(label="max_aspect_ratio: 0 disables the optional limit.")]),
        (OctreeElementType.TET, OctreeTetMixOptions, defaults.tet, []),
        (OctreeElementType.MIX, OctreeTetMixOptions, defaults.mix, []),
        (OctreeElementType.INFORMED, OctreeInformedOptions, defaults.informed,
         [CtrlLabel(label="Cell count 0 selects half the finest octree resolution.")]),
    ]

    # Use the same if/else structure and relative condition path as
    # structural_modeling_smart_options.
    branches: list[ASmartControl] = []
    for mode, option_type, instance, labels in reversed(methods):
        branches = [
            CtrlIf(
                condition=f"'$.mesh_type' == \"{mode.value}\"",
                when_true=[
                    CtrlGroup(
                        id=mode.value,
                        inner=labels + smartcontrols.smart_group_from_type(
                            option_type, instance
                        ),
                    )
                ],
                when_false=branches,
            )
        ]
    return CtrlGroup(
        id="root",
        inner=[
            CtrlSelect(
                label="Mesh type", id="mesh_type",
                options=[mode.value for mode in OctreeElementType],
                defaultValue=OctreeElementType.HEX.value,
            )
        ] + branches,
    )


@wbgeo_component(
    identifier="wbgeo:__internal__octree_mesh_smart_options_to_data",
    title="octree_mesh_smart_options_to_data",
)
def octree_mesh_smart_options_to_data(
    _input: SmartInputFormData,
) -> OctreeMeshOptions:
    """(Internal) convert the active group of the submitted form to options."""
    form = smartcontrols.form_data_as_dict(_input)
    root = form.get("root", {})
    mode = OctreeElementType(root.get("mesh_type", OctreeElementType.HEX))
    # A control update can leave old values for hidden branches in the form.
    # Do not validate or use them; only the active branch affects the mesh.
    selected = root.get(mode.value, {})
    return OctreeMeshOptions(
        root=OctreeMeshOptionsRoot(
            mesh_type=mode,
            **{mode.value: selected},
        )
    )


SmartOctreeMeshOptions = Annotated[
    OctreeMeshOptions,
    SmartInput(
        inputs=["geomodel_result"],
        to_form=octree_mesh_smart_options,
        to_data=octree_mesh_smart_options_to_data,
    ),
]


@wbgeo_component(
    description=(
        "Create a direct conforming hexahedral, tetrahedral or mixed mesh "
        "that preserves the resolved octree interfaces, or a size-controlled "
        "octree-informed structured mesh that approximates those interfaces."
    ),
    title="Create Octree Mesh",
    color=palette.MESH,
    border_color=palette.BORDER,
    group="Meshing",
    positionInGroup=966,
    identifier="wbgeo::meshing_create_octree_mesh",
    return_name="Mesh",
    input_checks=[pre_check_octree_grid],
)
def create_octree_mesh_workbench(
    geomodel_result: StructuralModelResults,
    options: SmartOctreeMeshOptions = None,
) -> MeshResults:
    """Create one of four octree meshes using the selected smart options.

    Args:
        geomodel_result: A computed structural model on an OctreeGrid.
        options: Mesh type and its relevant parameters; defaults to direct hex.
    """
    settings = options.root if options is not None else OctreeMeshOptionsRoot()
    return create_octree_mesh(
        geomodel_result=geomodel_result,
        mesh_type=settings.mesh_type,
        **settings.mesh_parameters(),
    )
