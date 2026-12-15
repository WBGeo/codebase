import numpy as np

def _for_mesh(data, mesh_id):
    """Return data in the *normal create_unstructured_mesh_data format*.

    Hierarchical loaders return {1: normal_data_for_mesh1,
    2: normal_data_for_mesh2}. Non-hierarchical data are applied to both
    meshes unchanged. A legacy two-item tuple is also supported.
    """
    if data is None:
        return None
    if isinstance(data, dict) and set(data.keys()).issubset({1, 2}):
        return data.get(mesh_id, [])
    if isinstance(data, tuple) and len(data) == 2:
        return data[mesh_id - 1]
    return data

# --------------------------------------------------
# Clip engineering objects to one mesh extent
# --------------------------------------------------

def _domain_frame(extent):
    """Return an affine frame for a 6-value AABB or an 8-corner box.

    World points are represented as p = origin + basis @ q, where q is in
    the unit cube [0, 1]^3.  For a legacy 6-value extent the basis is
    diagonal.  For an 8-corner domain the corner ordering follows WBGeo's
    domain convention: corner 0 is the origin and corners 1, 3, and 4
    define the three box edges.
    """
    arr = np.asarray(extent, dtype=float)
    if arr.ndim == 1 and arr.size == 6:
        xmin, xmax, ymin, ymax, zmin, zmax = arr
        origin = np.array([xmin, ymin, zmin], dtype=float)
        basis = np.diag([xmax - xmin, ymax - ymin, zmax - zmin])
    elif arr.size == 24:
        corners = arr.reshape(8, 3)
        origin = corners[0].copy()
        basis = np.column_stack((
            corners[1] - corners[0],
            corners[3] - corners[0],
            corners[4] - corners[0],
        ))
    else:
        raise ValueError(
            "Extent must be either 6 values "
            "[xmin, xmax, ymin, ymax, zmin, zmax] or 8 corner points."
        )
    if abs(np.linalg.det(basis)) < 1e-15:
        raise ValueError("Extent is degenerate and cannot define a 3-D domain.")
    return origin, basis, np.linalg.inv(basis)

def _to_domain_local(points, extent):
    origin, _, inv_basis = _domain_frame(extent)
    pts = np.asarray(points, dtype=float)
    return (pts - origin) @ inv_basis.T

def _from_domain_local(points, extent):
    origin, basis, _ = _domain_frame(extent)
    q = np.asarray(points, dtype=float)
    return origin + q @ basis.T

def _inside(point, extent, tol=1e-9):
    q = _to_domain_local(np.asarray(point, dtype=float), extent)
    return bool(np.all(q >= -tol) and np.all(q <= 1.0 + tol))

def _clip_segment_to_extent(p0, p1, extent, tol=1e-12):
    """Clip a world-coordinate segment to a 6-value or 8-corner domain."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)

    # In domain-local coordinates every supported extent is the unit cube.
    q0 = _to_domain_local(p0, extent)
    q1 = _to_domain_local(p1, extent)
    d = q1 - q0
    t0, t1 = 0.0, 1.0

    for axis in range(3):
        if abs(d[axis]) <= tol:
            if q0[axis] < -tol or q0[axis] > 1.0 + tol:
                return None
            continue
        a = (0.0 - q0[axis]) / d[axis]
        b = (1.0 - q0[axis]) / d[axis]
        enter, leave = min(float(a), float(b)), max(float(a), float(b))
        t0 = max(t0, enter)
        t1 = min(t1, leave)
        if t0 > t1 + tol:
            return None

    return p0 + t0 * (p1 - p0), p0 + t1 * (p1 - p0)

def _clip_wells(data, extent):
    if not data:
        return []
    result = []
    for well in data:
        pts = np.asarray(well, dtype=float).reshape(-1, 3)
        pieces = []
        current = []
        for a, b in zip(pts[:-1], pts[1:]):
            clipped = _clip_segment_to_extent(a, b, extent)
            if clipped is None:
                if len(current) >= 2:
                    pieces.append(current)
                current = []
                continue
            c0, c1 = clipped
            if not current:
                current = [c0, c1]
            elif np.allclose(current[-1], c0):
                if not np.allclose(current[-1], c1):
                    current.append(c1)
            else:
                if len(current) >= 2:
                    pieces.append(current)
                current = [c0, c1]
        if len(current) >= 2:
            pieces.append(current)
        for piece in pieces:
            clean = [piece[0]]
            for pt in piece[1:]:
                if not np.allclose(clean[-1], pt):
                    clean.append(pt)
            if len(clean) >= 2:
                result.append(tuple(np.asarray(clean).reshape(-1).tolist()))
    return result

def _clip_sources(data, extent):
    return [tuple(src) for src in (data or []) if _inside(src, extent)]

def _clip_shafts(data, extent):
    """Clip each cylinder axis segment; radius is kept unchanged."""
    result = []
    for shaft in data or []:
        vals = np.asarray(shaft, dtype=float).reshape(-1)
        if vals.size != 7:
            result.append(shaft)
            continue
        center, axis, radius = vals[:3], vals[3:6], float(vals[6])
        clipped = _clip_segment_to_extent(center, center + axis, extent)
        if clipped is None:
            continue
        start, end = clipped
        new_axis = end - start
        if np.linalg.norm(new_axis) > 1e-12:
            result.append(tuple(np.r_[start, new_axis, radius].tolist()))
    return result

def _clip_planes(data, extent):
    """Clamp legacy 4-corner planes in domain-local coordinates."""
    result = []
    for plane in data or []:
        pts = np.asarray(plane, dtype=float).reshape(-1, 3)
        if pts.shape[0] != 4:
            result.append(plane)
            continue
        q = _to_domain_local(pts, extent)
        q_clipped = np.clip(q, 0.0, 1.0)
        clipped = _from_domain_local(q_clipped, extent)
        if np.unique(np.round(clipped, 10), axis=0).shape[0] >= 3:
            result.append(tuple(clipped.reshape(-1).tolist()))
    return result

def _clip_ellipses(data, extent):
    """Keep ellipses whose conservative bounding sphere fits the domain."""
    result = []
    origin, basis, inv_basis = _domain_frame(extent)
    for ellipse in data or []:
        center = np.asarray(ellipse['center'], dtype=float)
        radius = float(max(ellipse['radii']))
        q = (center - origin) @ inv_basis.T
        # A world-space radius-R sphere maps to these conservative local
        # half-widths along each local coordinate axis.
        dq = radius * np.linalg.norm(inv_basis, axis=1)
        if np.all(q - dq >= -1e-9) and np.all(q + dq <= 1.0 + 1e-9):
            result.append(ellipse)
    return result

def _clip_triangulations(data, extent):
    if data is None:
        return None
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        return arr.reshape((0, 4)) if arr.ndim != 2 else arr
    q = _to_domain_local(arr[:, :3], extent)
    mask = np.all((q >= -1e-9) & (q <= 1.0 + 1e-9), axis=1)
    return arr[mask]

def _clip_objects_for_extent(extent, wells_, sources_, shafts_, planes_, ellipses_, triangulations_):
    return (
        _clip_wells(wells_, extent),
        _clip_sources(sources_, extent),
        _clip_shafts(shafts_, extent),
        _clip_planes(planes_, extent),
        _clip_ellipses(ellipses_, extent),
        _clip_triangulations(triangulations_, extent),
    )


def _world_to_frame_matrix(reference_world, params):
    matrix = np.eye(4, dtype=float)

    reference = np.asarray(reference_world, dtype=float)
    rotation_angle = params.get("rotation_angle", None)
    rotation_angle_translate = params.get("rotation_angle_translate", None)
    xt = params.get("xt", None)
    yt = params.get("yt", None)
    zt = params.get("zt", None)

    if rotation_angle is not None and rotation_angle_translate is not None:
        raise ValueError(
            "Use either rotation_angle or rotation_angle_translate, not both."
        )
    if rotation_angle is None and rotation_angle_translate is None:
        return matrix

    angle = rotation_angle if rotation_angle is not None else rotation_angle_translate
    theta = np.deg2rad(float(angle))
    c, s = np.cos(theta), np.sin(theta)
    xc = 0.5 * (reference[:, 0].min() + reference[:, 0].max())
    yc = 0.5 * (reference[:, 1].min() + reference[:, 1].max())

    matrix[0, :] = [c, -s, 0.0, -c * xc + s * yc]
    matrix[1, :] = [s,  c, 0.0, -s * xc - c * yc]

    if rotation_angle_translate is not None:
        if any(v is not None for v in (xt, yt, zt)) and not all(
            v is not None for v in (xt, yt, zt)
        ):
            raise ValueError("xt, yt, and zt must be provided together.")
        tx = 0.0 if xt is None else float(xt)
        ty = 0.0 if yt is None else float(yt)
        tz = 0.0 if zt is None else float(zt)
        zc = 0.5 * (reference[:, 2].min() + reference[:, 2].max())
        matrix[0, 3] += tx
        matrix[1, 3] += ty

        matrix[2, :] = [0.0, 0.0, 1.0, -zc + tz]
    return matrix
