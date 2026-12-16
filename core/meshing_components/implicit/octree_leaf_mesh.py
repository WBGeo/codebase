"""Meshes built from the original octree leaves, with local transitions.

All modes retain the parent octree leaf index of every element. Connectivity
uses meshio's hexahedron, wedge, tetra and pyramid node ordering.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import permutations, product
from types import SimpleNamespace
import logging
import warnings

import numpy as np

_LOG = logging.getLogger(__name__)
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_WIDTH = {"hexahedron": 8, "wedge": 6, "tetra": 4, "pyramid": 5}


def _mid(a, b):
    return tuple((x + y) * 0.5 for x, y in zip(a, b))


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _line(a, b):
    axis = next(k for k in range(3) if a[k] != b[k])
    return axis, tuple(a[k] for k in range(3) if k != axis)


def _leaf_geometry(grid, cells):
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


def _face_tiles(lo, hi, sizes, resolution, max_level):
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

    def tile(d, p, a, b, c, e, owners):
        corners = []
        for x, y in ((a,c), (b,c), (b,e), (a,e)):
            pt = [0, 0, 0]
            pt[d], pt[(d+1)%3], pt[(d+2)%3] = p, x, y
            corners.append(tuple(pt))
        tiles.append((d, corners, owners))
        for i, _ in owners:
            coverage[i, d, p] += (b-a)*(e-c)
        for x, y in zip(corners, corners[1:]+corners[:1]):
            key = _line(x, y)
            lines[key].update((x[key[0]], y[key[0]]))

    for (d,p), (minus,plus) in planes.items():
        if p == 0 or p == resolution[d]:
            for i,a,b,c,e in minus+plus:
                tile(d,p,a,b,c,e,((i,p==0),))
            continue
        for side, other, inward in ((minus,plus,True), (plus,minus,False)):
            lookup = {(a,c,b-a): i for i,a,b,c,e in other}
            for i,a,b,c,e in side:
                s = t = b-a
                while t <= 2**max_level:
                    hit = lookup.get((a//t*t,c//t*t,t))
                    if hit is not None:
                        if t > s or inward:
                            tile(d,p,a,b,c,e,((i,inward),(hit,not inward)))
                        break
                    t *= 2

    for i, (a,b,s) in enumerate(zip(lo,hi,sizes)):
        for d in range(3):
            for p in (a[d],b[d]):
                if coverage[i,d,p] != s*s:
                    raise ValueError("Incomplete or overlapping octree face coverage")

    lines = {k: sorted(v) for k,v in lines.items()}
    polygons = []
    counts = [0]*len(lo)
    regular = [True]*len(lo)
    for d,corners,owners in tiles:
        polygon = []
        for x,y in zip(corners,corners[1:]+corners[:1]):
            key = _line(x,y)
            axis = key[0]
            vals = lines[key]
            vals = vals[bisect_left(vals,min(x[axis],y[axis])):
                        bisect_right(vals,max(x[axis],y[axis]))]
            if x[axis] > y[axis]:
                vals = vals[::-1]
            for val in vals[:-1]:
                p = list(x)
                p[axis] = val
                polygon.append(tuple(p))
        polygons.append((d, polygon, owners))
        for i,_ in owners:
            counts[i] += 1
            if len(polygon) != 4:
                regular[i] = False
    regular = [r and n==6 for r,n in zip(regular,counts)]
    return polygons, regular


def _cross(a, b, c, d):
    """Signed twice-area in a plane normal to +axis d."""
    u,v = (d+1)%3,(d+2)%3
    return ((b[u]-a[u])*(c[v]-a[v])
            -(b[v]-a[v])*(c[u]-a[u]))


def _triangles(poly, d):
    """Triangulate a convex face, preserving collinear boundary nodes."""
    if len(poly) == 4:
        # Same min-to-max diagonal as the regular six-tetra cube template.
        return [(poly[0],poly[1],poly[2]), (poly[0],poly[2],poly[3])]
    p = list(poly)
    area = sum(_cross(p[0],p[j],p[j+1],d) for j in range(1,len(p)-1))
    result = []
    while len(p) > 3:
        for j in range(len(p)):
            a,b,c = p[j-1],p[j],p[(j+1)%len(p)]
            ear = _cross(a,b,c,d)
            if 0 < ear < area:
                result.append((a,b,c))
                del p[j]
                area -= ear
                break
        else:
            raise ValueError("Cannot triangulate octree face")
    if _cross(*p,d) <= 0:
        raise ValueError("Degenerate octree triangle")
    result.append(tuple(p))
    return result


def _edges_to_bisect(polygons):
    """Ensure every face polygon has even edge parity for all-quad meshing.

    Assign opposite vertex colors to edges, shortest first. Only edges that
    conflict with an existing coloring need an additional shared midpoint.
    """
    edges = {_edge(a,b) for _,p,_ in polygons for a,b in zip(p,p[1:]+p[:1])}
    parent = {}
    rank = {}
    parity = {}

    def find(a):
        if a not in parent:
            parent[a],rank[a],parity[a] = a,0,0
        if parent[a] != a:
            r,s = find(parent[a])
            parity[a] ^= s
            parent[a] = r
        return parent[a],parity[a]

    splits = set()
    for a,b in sorted(edges,key=lambda e:(sum(abs(x-y) for x,y in zip(*e)),e)):
        p,x = find(a)
        q,y = find(b)
        if p == q:
            if x == y:
                splits.add((a,b))
        else:
            if rank[p] < rank[q]:
                p,q = q,p
            parent[q] = p
            parity[q] = x^y^1
            if rank[p] == rank[q]:
                rank[p] += 1
    return splits


def _quadrangles(p, d, splits):
    poly = []
    for a,b in zip(p,p[1:]+p[:1]):
        poly.append(a)
        if _edge(a,b) in splits:
            poly.append(_mid(a,b))
    n = len(poly)
    if n == 4:
        return [tuple(poly)]
    if n%2:
        raise ValueError("Odd boundary in octree quadrangulation")

    def valid(q):
        return all(_cross(q[j-1],q[j],q[(j+1)%4],d)>0 for j in range(4))

    # Prefer no extra interior nodes, then one centre node.
    for offset in range(n):
        q = poly[offset:]+poly[:offset]
        fan = [(q[0],q[j],q[j+1],q[j+2]) for j in range(1,n-2,2)]
        if all(map(valid,fan)):
            return fan
    center = tuple((min(q[k] for q in poly)+max(q[k] for q in poly))*0.5
                   for k in range(3))
    for offset in (0,1):
        q = poly[offset:]+poly[:offset]
        fan = [(q[j],q[(j+1)%n],q[(j+2)%n],center) for j in range(0,n,2)]
        if all(map(valid,fan)):
            return fan

    # Fallback: strictly convex inset ring, with no new edge nodes.
    u,v = (d+1)%3,(d+2)%3
    radius = min(max(q[k] for q in poly)-min(q[k] for q in poly)
                 for k in (u,v))*0.2
    ring = []
    for q in poly:
        dist = sum((x-y)**2 for x,y in zip(q,center))**0.5
        ring.append(tuple(c+(x-c)*radius/dist for c,x in zip(center,q)))
    result = [(poly[j],poly[(j+1)%n],ring[(j+1)%n],ring[j])
              for j in range(n)]
    result.extend((ring[0],ring[j],ring[j+1],ring[j+2]) for j in range(1,n-2,2))
    if not all(map(valid,result)):
        raise ValueError("Degenerate octree quadrangle")
    return result


def _axis_index(axis):
    if axis not in ("x", "y", "z"):
        raise ValueError("Axis must be 'x', 'y' or 'z'")
    return "xyz".index(axis)


def _oriented_cube_corners(a, b, d):
    """Cube vertices ordered as a +d-facing bottom quad and matching top."""
    u,v = (d+1)%3,(d+2)%3
    result = []
    for bits in _CORNERS:
        q=[0,0,0]
        for k,bit in zip((u,v,d),bits):
            q[k]=b[k] if bit else a[k]
        result.append(tuple(q))
    return result


def leaf_elements(grid, cells, mode, conforming=True, transition_prisms=True,
                  prism_axis="y", max_cells=2_000_000, quality_transitions=False):
    """Return world-space nodes and (meshio type, connectivity, parent) groups.

    tetra: six tetrahedra per regular leaf; transition faces are triangulated.
    prism: conforming all-wedge mesh from triangulated projected leaves.
        prism_axis is the extrusion direction ('y' shows triangles in X-Z).
        In conforming=False mode, exactly two wedges per original leaf.
    mixed: original hexahedra retained wherever possible; wedges are introduced
        ONLY within transition leaves, with tetra/pyramid closures. Set
        transition_prisms=False for fewer elements (no transition wedges).
    pyramid: six pyramids per regular leaf, with local quad transitions.

    conforming=False: use exact regular templates. In prism mode split each
    leaf into two wedges; in mixed mode split only leaves with hanging nodes
    into two wedges and keep all other leaves as hexahedra. The original
    coarse-fine incompatibilities remain, and prism/hex interfaces may also
    be nonmatching. A warning is emitted on adaptive grids with hanging nodes.
    Such meshes are unsuitable for solvers requiring conforming interfaces.
    """
    if mode not in ("pyramid","mixed","tetra","prism"):
        raise ValueError("mode must be pyramid, mixed, tetra or prism")
    if mode=="mixed" and not conforming and not transition_prisms:
        raise ValueError("Nonconforming mixed mode requires transition_prisms=True")
    prism_d = _axis_index(prism_axis)
    if mode=="prism" and conforming:
        return conforming_prism_elements(
            grid, cells, extrusion_axis=prism_axis, max_cells=max_cells,
        )
    lo,hi,sizes,resolution = _leaf_geometry(grid,cells)
    polygons,regular = _face_tiles(lo,hi,sizes,resolution,grid.max_level)
    if not conforming and not all(regular):
        detail = (" Hex/prism interfaces can also be nonmatching."
                  if mode=="mixed" else "")
        warnings.warn("Original octree templates retain hanging nodes; "
                      "this mesh is nonconforming."+detail, UserWarning, stacklevel=2)

    points,ids = [],{}
    conn = defaultdict(list)
    parents = defaultdict(list)

    def node(p):
        key = tuple(p)
        if key not in ids:
            ids[key] = len(points)
            points.append(key)
        return ids[key]

    generated=0
    def emit(kind,p,i):
        nonlocal generated
        generated+=1
        if generated>max_cells:
            raise ValueError("Octree mesh exceeds max_cells; raise max_cells to continue")
        conn[kind].append([node(q) for q in p])
        parents[kind].append(i)

    transition = [not r and conforming for r in regular]
    if mode=="pyramid" and conforming:
        splits = _edges_to_bisect(polygons) if any(transition) else set()
        # Even a regular leaf may share an edge midpoint required by parity.
        for _,p,owners in polygons:
            if any(_edge(a,b) in splits for a,b in zip(p,p[1:]+p[:1])):
                for i,_ in owners:
                    transition[i] = True
    else:
        splits = set()

    _LOG.info("Octree %s: %d leaves (%d with hanging-node faces or edges; "
              "%d conforming transition leaves)",
              mode,len(lo),sum(not r for r in regular),sum(transition))
    centers = [_mid(a,b) for a,b in zip(lo,hi)]
    for i,(a,b) in enumerate(zip(lo,hi)):
        if transition[i]:
            continue
        c = [tuple(b[k] if bit[k] else a[k] for k in range(3)) for bit in _CORNERS]
        if mode=="prism" or (mode=="mixed" and not conforming and not regular[i]):
            # Diagonal on the two faces perpendicular to prism_axis.
            # No additional points or refinement; the six-node VTK/meshio
            # wedge ordering is kept positive for every extrusion direction.
            w = _oriented_cube_corners(a,b,prism_d)
            for tri in ((0,1,2),(0,2,3)):
                emit("wedge",[w[j] for j in tri]+[w[j+4] for j in tri],i)
        elif mode=="mixed":
            emit("hexahedron",c,i)
        elif mode=="tetra":
            # Freudenthal decomposition; positive orientation on each tetra.
            for p in permutations(range(3)):
                q = list(a)
                q[p[0]]=b[p[0]]
                u=tuple(q)
                q[p[1]]=b[p[1]]
                v=tuple(q)
                if sum(p[j]>p[k] for j in range(3) for k in range(j+1,3))%2:
                    u,v=v,u
                emit("tetra",[a,u,v,b],i)
        else:
            for f in ((0,1,2,3),(4,7,6,5),(0,4,5,1),
                      (1,5,6,2),(2,6,7,3),(3,7,4,0)):
                emit("pyramid",[c[j] for j in f]+[centers[i]],i)

    if any(transition):
        # Determine which mixed/prism leaves actually need triangular
        # transition faces. Split cones radially only for these leaves.
        layered = [False]*len(lo)
        if mode=="mixed" and transition_prisms:
            for d,p,owners in polygons:
                if len(p)>4:
                    for i,_ in owners:
                        if transition[i]:
                            layered[i]=True

        for d,p,owners in polygons:
            active = [(i,inward) for i,inward in owners if transition[i]]
            if not active:
                continue
            if mode=="pyramid":
                faces=_quadrangles(p,d,splits)
            elif mode=="tetra" or len(p)>4:
                faces=(_quality_triangles(p,d) if quality_transitions else _triangles(p,d))
            else:
                faces=[tuple(p)]
            for f in faces:
                for i,inward in active:
                    base=list(f if inward else f[::-1])
                    apex=centers[i]
                    if layered[i]:
                        inner=[_mid(q,apex) for q in base]
                        emit("wedge" if len(base)==3 else "hexahedron",base+inner,i)
                        base=inner
                    emit("tetra" if len(base)==3 else "pyramid",base+[apex],i)

    groups=[(kind,np.asarray(conn[kind],dtype=np.int64).reshape(-1,_WIDTH[kind]),
             np.asarray(parents[kind],dtype=np.int64)) for kind in _WIDTH if conn[kind]]
    _LOG.info("Octree %s: %s",mode,", ".join(f"{kind}={len(c)}" for kind,c,_ in groups))
    return np.asarray(grid.origin)+np.asarray(points)*np.asarray(grid.finest_spacing),groups


def _extruded_elements(grid, cells, extrusion_axis, max_cells, kind):
    """Build matching triangular/quad cross sections and extrude them.

    Project the original octree onto a common-refinement quadtree. Resolve
    edge hanging nodes using conforming triangles or quadrilaterals, and
    extrude the resulting faces along all original axial leaf boundaries.
    Every generated wedge or hexahedron belongs to exactly one original
    leaf. Projection and axial subdivision may propagate beyond individual
    3D transition leaves.
    """
    if kind not in ("wedge","hexahedron"):
        raise ValueError("Extruded element kind must be wedge or hexahedron")
    d = _axis_index(extrusion_axis)
    u,v = (d+1)%3,(d+2)%3
    if isinstance(max_cells,bool) or int(max_cells)!=max_cells or max_cells<=0:
        raise ValueError("max_cells must be a positive integer")
    lo,hi,sizes,resolution = _leaf_geometry(grid,cells)
    max_size = 2**grid.max_level
    axial = sorted({a[d] for a in lo}|{b[d] for b in hi})
    nslabs = len(axial)-1

    # A quadtree projection is dyadic. Mark every ancestor of every
    # projected leaf for subdivision, producing the common refinement.
    refine = set()
    for a,s in zip(lo,sizes):
        t = 2*s
        while t <= max_size:
            refine.add((a[u]//t*t,a[v]//t*t,t))
            t *= 2
    stack = [(a,b,max_size) for a in range(0,resolution[u],max_size)
             for b in range(0,resolution[v],max_size)]
    tiles = []
    while stack:
        a,b,s = stack.pop()
        if (a,b,s) in refine:
            half = s//2
            stack.extend((a+i*half,b+j*half,half)
                         for i in (0,1) for j in (0,1))
        else:
            tiles.append((a,b,s))
            if len(tiles)*nslabs > max_cells:
                raise ValueError("Projected conforming mesh exceeds max_cells; "
                                 "try a different extrusion_axis or raise max_cells.")
    tiles.sort()

    # Build atomic projected edges so all neighbouring tiles include the
    # same edge points, including hanging nodes from smaller tiles.
    lines = defaultdict(set)
    tile_corners = []
    for a,b,s in tiles:
        corners = []
        for x,y in ((a,b),(a+s,b),(a+s,b+s),(a,b+s)):
            p=[0,0,0]
            p[u],p[v]=x,y
            corners.append(tuple(p))
        tile_corners.append(corners)
        for x,y in zip(corners,corners[1:]+corners[:1]):
            key=_line(x,y)
            lines[key].update((x[key[0]],y[key[0]]))
    lines={key:sorted(vals) for key,vals in lines.items()}
    polygons=[]
    for i,corners in enumerate(tile_corners):
        polygon=[]
        for x,y in zip(corners,corners[1:]+corners[:1]):
            key=_line(x,y)
            k=key[0]
            vals=lines[key]
            vals=vals[bisect_left(vals,min(x[k],y[k])):
                      bisect_right(vals,max(x[k],y[k]))]
            if x[k]>y[k]:
                vals=vals[::-1]
            for z in vals[:-1]:
                p=list(x)
                p[k]=z
                polygon.append(tuple(p))
        polygons.append((d,polygon,((i,True),)))

    edge_splits = (_edges_to_bisect(polygons)
                   if kind=="hexahedron" and any(len(p)>4 for _,p,_ in polygons)
                   else set())
    points,ids,faces,face_tile=[],{},[],[]
    for i,(_,poly,_) in enumerate(polygons):
        subdivisions=(_quadrangles(poly,d,edge_splits) if kind=="hexahedron"
                      else _triangles(poly,d))
        for face in subdivisions:
            face_ids=[]
            for point in face:
                if point not in ids:
                    ids[point]=len(points)
                    points.append(point)
                face_ids.append(ids[point])
            faces.append(face_ids)
            face_tile.append(i)
            if len(faces)*nslabs > max_cells:
                raise ValueError("Conforming mesh exceeds max_cells after face "
                                 "subdivision; try a different extrusion_axis "
                                 "or raise max_cells.")

    # Parent lookup at exact integer-doubled cell centres. The projection
    # tiling and axial boundaries are a refinement of every original leaf,
    # hence each tile/slab pair belongs to just one original leaf.
    lookup={(s,*a):i for i,(s,a) in enumerate(zip(sizes,lo))}
    owner=np.empty((nslabs,len(tiles)),dtype=np.int64)
    for i,(a,b,s) in enumerate(tiles):
        xyz2=[0,0,0]
        xyz2[u],xyz2[v]=2*a+s,2*b+s
        for j,(low,high) in enumerate(zip(axial,axial[1:])):
            xyz2[d]=low+high
            t=s
            while t<=max_size:
                hit=lookup.get((t,*(x//(2*t)*t for x in xyz2)))
                if hit is not None:
                    owner[j,i]=hit
                    break
                t*=2
            else:
                raise ValueError("Projected element has no parent octree leaf")

    npoints=len(points)
    nodes=np.tile(np.asarray(points,dtype=float),(len(axial),1))
    nodes[:,d]=np.repeat(axial,npoints)
    nodes=np.asarray(grid.origin)+nodes*np.asarray(grid.finest_spacing)
    faces=np.asarray(faces,dtype=np.int64)
    offsets=(np.arange(nslabs,dtype=np.int64)*npoints)[:,None,None]
    bottom=faces[None,:,:]+offsets
    conn=np.concatenate((bottom,bottom+npoints),axis=2).reshape(-1,_WIDTH[kind])
    parents=owner[:,np.asarray(face_tile,dtype=np.int64)].ravel()
    _LOG.info("Conforming %s (%s): %d projected tiles, %d cross-section faces, "
              "%d axial slabs, %d cells",kind,extrusion_axis,len(tiles),
              len(faces),nslabs,len(conn))
    return nodes,[(kind,conn,parents)]


def conforming_hex_elements(grid, cells, extrusion_axis="y", max_cells=2_000_000):
    """Compatibility entry point for the rectangular Cartesian hex closure.

    The legacy extrusion_axis argument is validated but no longer controls
    the axis-aligned three-dimensional construction.
    """
    _axis_index(extrusion_axis)
    return cartesian_hex_elements(grid,cells,max_cells=max_cells)


def conforming_prism_elements(grid, cells, extrusion_axis="y", max_cells=2_000_000):
    """Create only triangular prisms, two per regular projected tile/slab.

    Hanging edges are resolved by local triangulation of the projected
    tiles; additional axial/projected subdivisions may be needed on an
    adaptive 3D octree. All internal faces match exactly.
    """
    return _extruded_elements(grid,cells,extrusion_axis,max_cells,"wedge")


def check_face_conformity(nodes, cell_blocks):
    """Check a mesh on a rectangular domain for unmatched internal faces.

    cell_blocks: iterable of (meshio cell type, connectivity array).
    A conforming internal face has exactly two owners with the same node IDs.
    One-owner faces are permitted only on the domain's exterior planes.
    Returns (number of matched interior faces, number of exterior faces).
    Raises ValueError for unmatched internal or nonmanifold faces.
    """
    faces = {
        "tetra": ((0,1,2),(0,3,1),(1,3,2),(2,3,0)),
        "pyramid": ((0,1,2,3),(0,4,1),(1,4,2),(2,4,3),(3,4,0)),
        "wedge": ((0,1,2),(3,5,4),(0,3,4,1),(1,4,5,2),(2,5,3,0)),
        "hexahedron": ((0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),
                       (2,6,7,3),(3,7,4,0)),
    }
    nodes=np.asarray(nodes,dtype=float)
    if nodes.ndim!=2 or nodes.shape[1]!=3 or not len(nodes):
        raise ValueError("Invalid nodes for face conformity check")
    low,high=nodes.min(axis=0),nodes.max(axis=0)
    tol=np.maximum(high-low,1.0)*1e-10
    rows=defaultdict(list)
    for kind,conn in cell_blocks:
        if kind not in faces:
            raise ValueError(f"Unsupported cell type for conformity check: {kind}")
        conn=np.asarray(conn,dtype=np.int64)
        if conn.ndim!=2 or conn.shape[1]!=_WIDTH[kind]:
            raise ValueError(f"Invalid {kind} connectivity")
        if np.any(conn<0) or np.any(conn>=len(nodes)):
            raise ValueError(f"Invalid node index in {kind} connectivity")
        for f in faces[kind]:
            rows[len(f)].append(np.sort(conn[:,f],axis=1))
    if not rows:
        raise ValueError("Cannot check an empty mesh")
    matched=exterior=0
    for chunks in rows.values():
        unique,counts=np.unique(np.concatenate(chunks,axis=0),axis=0,return_counts=True)
        if np.any(counts>2):
            raise ValueError(f"Nonmanifold mesh: {np.count_nonzero(counts>2)} faces have more than two owners")
        singles=unique[counts==1]
        xyz=nodes[singles]
        boundary=np.any(np.all(np.abs(xyz-low)<=tol,axis=1)|
                        np.all(np.abs(xyz-high)<=tol,axis=1),axis=1)
        if np.any(~boundary):
            bad=xyz[np.flatnonzero(~boundary)[0]].mean(axis=0)
            raise ValueError(f"Nonconforming mesh: {np.count_nonzero(~boundary)} unmatched "
                             f"internal faces (example centre {bad.tolist()})")
        matched+=int(np.count_nonzero(counts==2))
        exterior+=len(singles)
    return matched,exterior


def _quality_triangles(poly, d):
    """Use a centre fan for hanging-edge polygons instead of long ear cuts.

    With 2:1 edge/corner balance, atomic boundary segments of an overlap
    square are at least half the tile side. Its centre fan consequently
    avoids the long thin triangles of an arbitrary ear triangulation.
    """
    if len(poly)==4:
        return _triangles(poly,d)
    center=tuple((min(p[k] for p in poly)+max(p[k] for p in poly))*0.5
                 for k in range(3))
    return [(p,q,center) for p,q in zip(poly,poly[1:]+poly[:1])]


def _cell_limit(max_cells):
    if isinstance(max_cells,bool) or int(max_cells)!=max_cells or max_cells<=0:
        raise ValueError("max_cells must be a positive integer")
    return int(max_cells)


def cartesian_hex_elements(grid, cells, max_cells=2_000_000):
    """Axis-aligned conforming closure of the octree, with rectangular hexes.

    Every original leaf boundary coordinate is included in its global axis
    spacing list. Propagating cuts through neighbouring cells eliminates
    all hanging faces and edges. This is the coarsest Cartesian tensor grid
    containing every original axis-aligned leaf boundary, not a local
    nonrectangular transition mesh. It may approach the finest regular grid.
    Every output cell is contained in exactly one original octree leaf.
    """
    max_cells=_cell_limit(max_cells)
    lo,hi,sizes,_=_leaf_geometry(grid,cells)
    edges=[np.asarray(sorted({a[d] for a in lo}|{b[d] for b in hi}),
                      dtype=np.int64) for d in range(3)]
    nx,ny,nz=(len(e)-1 for e in edges)
    total=nx*ny*nz
    if total>max_cells:
        raise ValueError(f"Conforming Cartesian mesh needs {total:,} hexahedra, "
                         f"exceeding max_cells={max_cells:,}")
    cuts=[{int(value):i for i,value in enumerate(e)} for e in edges]
    owner=np.full((nx,ny,nz),-1,dtype=np.int64)
    for i,(a,b) in enumerate(zip(lo,hi)):
        sub=tuple(slice(cuts[d][a[d]],cuts[d][b[d]]) for d in range(3))
        owner[sub]=i
    if np.any(owner<0):
        raise ValueError("Cartesian closure does not cover the octree domain")
    x,y,z=np.meshgrid(*edges,indexing="ij")
    nodes=np.column_stack((x.ravel(),y.ravel(),z.ravel())).astype(float)
    nodes=np.asarray(grid.origin)+nodes*np.asarray(grid.finest_spacing)
    del x,y,z
    indices=np.arange((nx+1)*(ny+1)*(nz+1),dtype=np.int64).reshape(nx+1,ny+1,nz+1)
    conn=np.column_stack([indices[:-1,:-1,:-1].ravel(),indices[1:,:-1,:-1].ravel(),
        indices[1:,1:,:-1].ravel(),indices[:-1,1:,:-1].ravel(),
        indices[:-1,:-1,1:].ravel(),indices[1:,:-1,1:].ravel(),
        indices[1:,1:,1:].ravel(),indices[:-1,1:,1:].ravel()])
    _LOG.info("Cartesian all-hex: %d x %d x %d cells",nx,ny,nz)
    return nodes,[("hexahedron",conn,owner.ravel())]


_BALANCE_DIRECTIONS = tuple(v for v in product((-1,0,1),repeat=3)
                            if v!=(0,0,0))


def _split_working_leaves(leaves, selected, max_cells):
    """Split original or temporary leaves, keeping their original parent."""
    if len(leaves)+7*len(selected)>max_cells:
        raise ValueError("Octree quality refinement exceeds max_cells")
    for key in sorted(selected):
        s,x,y,z=key
        if s<=1:
            raise ValueError("Cannot refine beyond original finest octree level")
        parent=leaves.pop(key)
        h=s//2
        for i,j,k in product((0,1),repeat=3):
            leaves[h,x+i*h,y+j*h,z+k*h]=parent


def _unbalanced_leaves(leaves,resolution,max_size):
    """Find coarse leaves more than one level above any touching leaf.

    Small grids use a temporary finest-lattice owner map; sparse ancestor
    lookups are used for larger grids. No structural interpolation is done.
    Both paths include faces, edges and corners (26-neighbour balance).
    """
    keys=list(leaves)
    if max_size<4:
        return set()
    if int(np.prod(resolution,dtype=object))<=4_000_000:
        owner=np.empty(resolution,dtype=np.int32)
        levels=np.empty(len(keys),dtype=np.int16)
        for i,(s,x,y,z) in enumerate(keys):
            owner[x:x+s,y:y+s,z:z+s]=i
            levels[i]=s.bit_length()-1
        marked=np.zeros(len(keys),dtype=bool)
        for delta in _BALANCE_DIRECTIONS:
            # One orientation per opposite pair suffices.
            if next(v for v in delta if v)!=1:
                continue
            a=tuple(slice(0,-1) if d==1 else slice(1,None) if d==-1 else slice(None)
                    for d in delta)
            b=tuple(slice(1,None) if d==1 else slice(0,-1) if d==-1 else slice(None)
                    for d in delta)
            left,right=owner[a],owner[b]
            diff=levels[left]-levels[right]
            marked[left[diff>1]]=True
            marked[right[diff< -1]]=True
        return {keys[i] for i in np.flatnonzero(marked)}

    marked=set()
    for s,x,y,z in keys:
        if s*4>max_size:
            continue
        a=(x,y,z)
        choices=tuple((v-1,v+s//2,v+s) for v in a)
        for delta in _BALANCE_DIRECTIONS:
            point=tuple(choices[k][delta[k]+1] for k in range(3))
            if any(p<0 or p>=resolution[k] for k,p in enumerate(point)):
                continue
            t=4*s
            while t<=max_size:
                hit=(t,*(p//t*t for p in point))
                if hit in leaves:
                    marked.add(hit)
                    break
                t*=2
    return marked


def _balance_working_leaves(leaves,resolution,max_size,max_cells):
    """2:1 face/edge/corner balancing, only on the temporary mesh geometry."""
    added=0
    while True:
        bad=_unbalanced_leaves(leaves,resolution,max_size)
        if not bad:
            return added
        _split_working_leaves(leaves,bad,max_cells)
        added+=7*len(bad)


def _working_cells(leaves,max_level):
    keys=sorted(leaves)
    level=np.asarray([max_level-(s.bit_length()-1) for s,*_ in keys],
                     dtype=np.int64)
    ijk=np.asarray([(x//s,y//s,z//s) for s,x,y,z in keys],dtype=np.int64)
    parents=np.asarray([leaves[k] for k in keys],dtype=np.int64)
    return SimpleNamespace(level=level,ijk=ijk),keys,parents


_QUALITY_FACES = {
    "tetra": ((0,1,2),(0,3,1),(1,3,2),(2,3,0)),
    "pyramid": ((0,1,2,3),(0,4,1),(1,4,2),(2,4,3),(3,4,0)),
    "wedge": ((0,1,2),(3,5,4),(0,3,4,1),(1,4,5,2),(2,5,3,0)),
    "hexahedron": ((0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),
                   (2,6,7,3),(3,7,4,0)),
}


def _acute_angle(a,b):
    """Distance from 0 or 180 degrees, treating a degenerate angle as zero."""
    scale=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    result=np.ones(len(a),dtype=float)
    np.divide(np.abs(np.einsum("ij,ij->i",a,b)),scale,out=result,where=scale>0)
    return np.degrees(np.arccos(np.clip(result,0.0,1.0)))


def element_min_angles(nodes, kind, connectivity, batch_size=65536):
    """Per-element minimum angle margin (degrees) for planar-faced cells.

    Measures BOTH face-corner angles and edge dihedral angles, taking
    min(angle, 180-angle), so nearly flat as well as very acute angles are
    detected. Applies to the planar tetra/pyramid/hex/wedge templates here.
    Does not replace Jacobian or solver-specific quality checks.
    """
    if kind not in _QUALITY_FACES:
        raise ValueError(f"Unsupported angle-quality element type: {kind}")
    nodes=np.asarray(nodes,dtype=float)
    conn=np.asarray(connectivity,dtype=np.int64)
    if conn.ndim!=2 or conn.shape[1]!=_WIDTH[kind]:
        raise ValueError(f"Invalid {kind} connectivity")
    faces=_QUALITY_FACES[kind]
    neighbours=[(i,j) for i in range(len(faces)) for j in range(i)
                if len(set(faces[i])&set(faces[j]))==2]
    result=np.empty(len(conn),dtype=float)
    for start in range(0,len(conn),batch_size):
        points=nodes[conn[start:start+batch_size]]
        quality=np.full(len(points),90.0)
        normals=[]
        for f in faces:
            for j,k in enumerate(f):
                a=points[:,f[j-1]]-points[:,k]
                b=points[:,f[(j+1)%len(f)]]-points[:,k]
                np.minimum(quality,_acute_angle(a,b),out=quality)
            normals.append(np.cross(points[:,f[1]]-points[:,f[0]],
                                    points[:,f[2]]-points[:,f[0]]))
        for i,j in neighbours:
            np.minimum(quality,_acute_angle(normals[i],normals[j]),out=quality)
        result[start:start+len(points)]=quality
    return result


def mesh_minimum_angle(nodes, cell_blocks):
    """Minimum face/dihedral angle margin per cell type, in degrees."""
    minimum={}
    for kind,conn in cell_blocks:
        angles=element_min_angles(nodes,kind,conn)
        if len(angles):
            minimum[kind]=min(minimum.get(kind,90.0),float(angles.min()))
    return minimum


def quality_leaf_elements(grid,cells,mode,min_angle_degrees=20.0,
                          max_cells=2_000_000,transition_prisms=False):
    """Conforming adaptive tetra or mixed mesh with an explicit angle floor.

    First enforce 2:1 balance in all touching directions on a temporary
    copy of the leaf geometry. Mesh regular cubes with six tetrahedra
    or one hex; use local centre-fan transition templates. Refine the
    parents of any under-threshold elements and balance again until the
    floor is met. Every element inherits its ORIGINAL structural leaf.
    Raises rather than returning a below-threshold mesh if limits are met.
    """
    if mode not in ("tetra","mixed"):
        raise ValueError("quality mode must be tetra or mixed")
    max_cells=_cell_limit(max_cells)
    threshold=float(min_angle_degrees)
    if not np.isfinite(threshold) or not 0<threshold<90:
        raise ValueError("min_angle_degrees must be between 0 and 90")
    lo,hi,sizes,resolution=_leaf_geometry(grid,cells)
    leaves={(s,*a):i for i,(s,a) in enumerate(zip(sizes,lo))}
    if len(leaves)>max_cells:
        raise ValueError("Original octree exceeds max_cells")
    for iteration in range(32):
        added=_balance_working_leaves(leaves,resolution,2**grid.max_level,max_cells)
        work,keys,original=_working_cells(leaves,grid.max_level)
        _LOG.info("Quality %s pass %d: %d working leaves (%d added by balancing)",
                  mode,iteration+1,len(keys),added)
        nodes,groups=leaf_elements(grid,work,mode,conforming=True,
                                  transition_prisms=transition_prisms,
                                  max_cells=max_cells,quality_transitions=True)
        bad=set()
        actual=90.0
        for kind,conn,parents in groups:
            angles=element_min_angles(nodes,kind,conn)
            if len(angles):
                actual=min(actual,float(angles.min()))
                bad.update(int(i) for i in np.unique(parents[angles<threshold-1e-8]))
        if not bad:
            _LOG.info("Quality %s: minimum angle margin %.3f degrees",mode,actual)
            return nodes,[(k,a,original[p]) for k,a,p in groups]
        # If a failing fine leaf cannot be split, a coarser neighbour could
        # only affect it through its boundary tiling. Under 2:1 balancing
        # such fine templates already have regular boundary polygons.
        # Report the achieved angle rather than silently relaxing the floor.
        splittable={keys[i] for i in bad if keys[i][0]>1}
        if len(splittable)!=len(bad):
            raise ValueError(f"Minimum angle {actual:.2f} degrees is below "
                             f"the requested {threshold:.2f} degrees at the "
                             "finest octree level. Try a lower angle threshold "
                             "or adjust the grid aspect ratio.")
        del nodes,groups
        _split_working_leaves(leaves,splittable,max_cells)
    raise ValueError("Mesh quality refinement did not converge within 32 passes")
