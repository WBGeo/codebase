"""
Fault offset terms ("fault drift") for interpolating a group across its faults.

With strict fault domains (the default), each fault block is interpolated on its own, from its own
data only. With a fault drift, a group is interpolated once over all fault blocks, and every fault
that affects the group adds an offset to the scalar field on one side of the fault. The kernel part
of the field (kriging or RBF) runs across the fault, so data on both sides inform each other, and
a block with little or no data takes the trend of its neighbours (the approach GemPy takes for
faults, see de la Varga et al. 2019).

For every active fault ``j`` the side function ``F_j(x)`` is 1 on the positive side of the fault
(fault scalar field above its isovalue, the side of the fault's ``domain_mask``) and 0 on the
other. Two forms of the offset are available (:class:`FaultOffsetMode`):

- ``CONSTANT``: ``b_j * F_j(x)``, one offset per fault, estimated with the data.
- ``DAMPED_LINEAR``: ``(b_j + s_jx x' + s_jy y' + s_jz z') * F_j(x)``, an offset that may change
  linearly along the fault (``x', y', z'`` are the coordinates scaled to -0.5..0.5 over the model
  extent). The slopes get a Gaussian prior with standard deviation ``FAULT_OFFSET_SLOPE_PRIOR``
  (in scalar value units, i.e. the spacing between two surfaces, as change across the model), so
  with few data the offset stays close to constant and only data that clearly ask for it make it
  vary.

Both enter the interpolation as extra columns of the drift (polynomial) block of the kriging or RBF
system. The damping is ``-1 / prior**2`` on the diagonal of the slope rows. Because the scale of
an RBF kernel is arbitrary, the kernel block is first scaled to the data (maximum likelihood
estimate of the process variance), so the prior means the same for every method.

LoopStructural's FDI and PLI solve a sparse least-squares system on a grid or mesh of nodes instead; there the
fault terms are extra columns of that system (:func:`solve_discrete_with_fault_drift`).
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple, TypeAlias

import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from core.structural_modeling_components.structural_objects.structural_objects import FaultOffsetMode

logger = logging.getLogger(__name__)

FloatArray: TypeAlias = npt.NDArray[np.floating]
Extent6: TypeAlias = Tuple[float, float, float, float, float, float]

# Prior standard deviation of the change of a fault offset across the whole model, in scalar value
# units (one unit = the spacing between two consecutive surfaces of the group), with the kernel
# scaled to the data (maximum likelihood). Chosen on the synthetic models of
# tests/tests_structural_modeling_components/test_fault_drift.py as a cautious compromise: with only
# 2-4 hanging-wall points the throw stays close to constant (true 120 m -> about 110-185 m), with 12
# points a throw varying from 50 to 200 m is followed clearly better than by CONSTANT (RBF 95 -> 98 %,
# UK 93 -> 94 % of the hanging wall). Larger values (2-5) follow varying throws better but let few
# data bend the offset unrealistically. Ordinary Kriging has no regional trend: its kernel absorbs
# the variation and its damped offset stays almost constant.
FAULT_OFFSET_SLOPE_PRIOR: float = 1.0

# Upper limit on the number of surface points of a group for a fault drift: the drift needs one
# dense global system over all points (no moving window).
FAULT_DRIFT_MAX_POINTS: int = 8000


@dataclass
class FaultSideField:
    """
    One fault's side function ``F(x)``: 1 where the fault's scalar field is above its isovalue.

    The field is given on the cell centres of a regular grid (normally the model grid padded by
    a few cells) and interpolated trilinearly in between; outside the grid it is extrapolated.

    Attributes:
        name: Fault name.
        field: Fault scalar field, XYZ, on the cell centres described by ``origin``/``spacing``.
        isovalue: Scalar value of the fault surface.
        origin: Centre of the first cell (x, y, z).
        spacing: Cell size (dx, dy, dz).
    """
    name: str
    field: FloatArray
    isovalue: float
    origin: Tuple[float, float, float]
    spacing: Tuple[float, float, float]
    _interp: Optional[RegularGridInterpolator] = field(default=None, init=False, repr=False)

    def _interpolator(self) -> RegularGridInterpolator:
        if self._interp is None:
            axes = tuple(o + d * np.arange(n) for o, d, n in zip(self.origin, self.spacing, self.field.shape))
            self._interp = RegularGridInterpolator(axes, self.field, method="linear", bounds_error=False,
                                                   fill_value=None)
        return self._interp

    def side(self, xyz: FloatArray) -> FloatArray:
        """1.0 on the positive side of the fault, 0.0 on the other, at points of shape (M, 3)."""
        values = self._interpolator()(np.asarray(xyz, dtype=np.float64).reshape(-1, 3))
        return (values > self.isovalue).astype(np.float64)


@dataclass
class CellFaultSide:
    """
    One fault's side function ``F(x)`` from a fault field stored per cell (e.g. on an Octree Grid).

    The field at a point is a local linear fit through the values at the nearest cell centres,
    so the side is placed within the cells, as the trilinear interpolation of
    :class:`FaultSideField` does on a regular grid (the cell containing a point can lie across
    the fault from it). Near a fault the cells are at the finest level. Outside the grid the
    fit extrapolates.

    Attributes:
        name: Fault name.
        values: Fault scalar field per cell.
        isovalue: Scalar value of the fault surface.
        centers: Cell centres, shape (n_cells, 3).
        n_neighbors: Number of cell centres in each local fit.
    """
    name: str
    values: FloatArray
    isovalue: float
    centers: FloatArray
    n_neighbors: int = 10
    _tree: Optional[cKDTree] = field(default=None, init=False, repr=False)

    def field_at(self, xyz: FloatArray) -> FloatArray:
        """The fault field at points of shape (M, 3), by local linear fits."""
        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if self._tree is None:
            self._tree = cKDTree(np.asarray(self.centers, dtype=np.float64))
        k = min(self.n_neighbors, len(self.values))
        dist, idx = self._tree.query(points, k=k)
        dist, idx = dist.reshape(len(points), k), idx.reshape(len(points), k)
        d = np.asarray(self.centers, dtype=np.float64)[idx] - points[:, None, :]       # (M, k, 3)
        scale = np.maximum(dist.max(axis=1, keepdims=True), 1e-12)
        w = 1.0 / (dist / scale + 1e-3)                                                 # (M, k)
        A = np.concatenate([np.ones((len(points), k, 1)), d / scale[..., None]], axis=2)  # (M, k, 4)
        Aw = A * w[..., None]
        normal = np.einsum("mki,mkj->mij", Aw, A) + 1e-9 * np.eye(4)
        rhs = np.einsum("mki,mk->mi", Aw, np.asarray(self.values, dtype=np.float64)[idx])
        return np.linalg.solve(normal, rhs[..., None])[:, 0, 0]

    def side(self, xyz: FloatArray) -> FloatArray:
        """1.0 on the positive side of the fault, 0.0 on the other, at points of shape (M, 3)."""
        return (self.field_at(xyz) > self.isovalue).astype(np.float64)


class FaultSide(Protocol):
    """What the fault drift needs of a fault: its name and its side function."""
    name: str

    def side(self, xyz: FloatArray) -> FloatArray: ...


@dataclass
class FaultDriftTerms:
    """
    The fault offset terms of one group: which faults, which form of the offset, and the solver.

    Attributes:
        faults: Side functions of the faults that affect the group.
        mode: ``CONSTANT`` or ``DAMPED_LINEAR``.
        extent: Model extent, used to scale the coordinates of the slope terms.
        slope_prior: Prior standard deviation of the slope terms (``DAMPED_LINEAR`` only).
    """
    faults: List[FaultSide]
    mode: FaultOffsetMode
    extent: Extent6
    slope_prior: float = FAULT_OFFSET_SLOPE_PRIOR

    def __post_init__(self) -> None:
        if self.mode not in (FaultOffsetMode.CONSTANT, FaultOffsetMode.DAMPED_LINEAR):
            raise ValueError(f"A fault drift needs mode CONSTANT or DAMPED_LINEAR, got {self.mode!r}.")

    @property
    def fault_names(self) -> List[str]:
        return [f.name for f in self.faults]

    @property
    def terms_per_fault(self) -> int:
        return 1 if self.mode == FaultOffsetMode.CONSTANT else 4

    @property
    def n_columns(self) -> int:
        return len(self.faults) * self.terms_per_fault

    def scaled_coordinates(self, xyz: FloatArray) -> FloatArray:
        """Coordinates scaled to -0.5..0.5 over the model extent."""
        lo = np.array(self.extent[::2], dtype=np.float64)
        hi = np.array(self.extent[1::2], dtype=np.float64)
        return (np.asarray(xyz, dtype=np.float64).reshape(-1, 3) - lo) / np.maximum(hi - lo, 1e-12) - 0.5

    def sides(self, xyz: FloatArray, fixed_sides: Optional[Sequence[float]] = None) -> FloatArray:
        """``F_j`` at the points, shape (M, n_faults); ``fixed_sides`` replaces them by constants."""
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if fixed_sides is not None:
            return np.broadcast_to(np.asarray(fixed_sides, dtype=np.float64), (len(xyz), len(self.faults))).copy()
        return np.column_stack([f.side(xyz) for f in self.faults]) if self.faults else np.empty((len(xyz), 0))

    def columns(self, xyz: FloatArray, fixed_sides: Optional[Sequence[float]] = None) -> FloatArray:
        """
        The drift columns at the points, shape (M, n_columns), fault by fault:
        ``F`` (CONSTANT) or ``F, F x', F y', F z'`` (DAMPED_LINEAR).
        """
        sides = self.sides(xyz, fixed_sides)
        if self.mode == FaultOffsetMode.CONSTANT:
            return sides
        q = self.scaled_coordinates(xyz)
        cols = []
        for j in range(len(self.faults)):
            f = sides[:, j]
            cols.extend([f, f * q[:, 0], f * q[:, 1], f * q[:, 2]])
        return np.column_stack(cols) if cols else np.empty((len(q), 0))

    def damping(self) -> FloatArray:
        """Diagonal of the drift block for the fault columns: 0 (free) or -1/prior**2 (slopes)."""
        if self.mode == FaultOffsetMode.CONSTANT:
            return np.zeros(self.n_columns)
        d = np.zeros(self.n_columns)
        for j in range(len(self.faults)):
            d[4 * j + 1:4 * j + 4] = -1.0 / self.slope_prior ** 2
        return d

    def offsets(self, coefficients: FloatArray, xyz: FloatArray) -> FloatArray:
        """Offset of each fault at the points (as if on the positive side), shape (M, n_faults)."""
        c = np.asarray(coefficients, dtype=np.float64)
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if self.mode == FaultOffsetMode.CONSTANT:
            return np.broadcast_to(c, (len(xyz), len(self.faults))).copy()
        q = self.scaled_coordinates(xyz)
        out = np.empty((len(xyz), len(self.faults)))
        for j in range(len(self.faults)):
            b = c[4 * j:4 * j + 4]
            out[:, j] = b[0] + q @ b[1:]
        return out


@dataclass
class DriftSolution:
    """Solution of a kernel system with free drift columns and fault drift columns.

    The field at x is ``scale * k(x)ᵀ w + p(x)ᵀ c_free + f(x)ᵀ c_fault``.
    """
    w: FloatArray
    c_free: FloatArray
    c_fault: FloatArray
    scale: float


def solve_with_fault_drift(
        kernel_matrix: FloatArray,
        free_columns: FloatArray,
        values: FloatArray,
        fault_columns: FloatArray,
        fault_damping: FloatArray,
) -> DriftSolution:
    """
    Solve the saddle-point system of a kernel interpolation with extra (fault) drift columns.

    ::

        [ s K   P    Fc ] [w      ]   [v]
        [ Pᵀ    0    0  ] [c_free ] = [0]
        [ Fcᵀ   0    D  ] [c_fault]   [0]

    ``K`` is the kernel (or negative variogram) matrix of the data, ``P`` the free drift columns
    (polynomial, unbiasedness), ``Fc`` the fault columns and ``D`` their damping diagonal. ``s``
    scales the kernel to the data: the maximum likelihood estimate of the process variance from
    the fit without fault columns, so a prior on the fault slopes has the same meaning for every
    kernel. Undamped fault columns (``D = 0``) are not affected by ``s``.

    Parameters
    ----------
    kernel_matrix : (n, n)
    free_columns : (n, p)
    values : (n,)
    fault_columns : (n, m)
    fault_damping : (m,)
    """
    K = np.asarray(kernel_matrix, dtype=np.float64)
    P = np.asarray(free_columns, dtype=np.float64).reshape(len(K), -1)
    v = np.asarray(values, dtype=np.float64)
    Fc = np.asarray(fault_columns, dtype=np.float64).reshape(len(K), -1)
    n, p, m = len(v), P.shape[1], Fc.shape[1]

    # Kernel scale: s = vᵀ w0 / (n - p) from the fit with the free columns only (wᵀ K w = vᵀ w).
    scale = 1.0
    if np.any(fault_damping != 0):
        A0 = np.block([[K, P], [P.T, np.zeros((p, p))]])
        w0 = _solve(A0, np.r_[v, np.zeros(p)])[:n]
        energy = float(v @ w0) / max(n - p, 1)
        if np.isfinite(energy) and energy > 1e-12:
            scale = energy
        else:
            logger.debug("Fault drift: kernel scale estimate %.3g not usable, using 1.", energy)

    A = np.zeros((n + p + m, n + p + m))
    A[:n, :n] = scale * K
    A[:n, n:n + p] = P
    A[n:n + p, :n] = P.T
    A[:n, n + p:] = Fc
    A[n + p:, :n] = Fc.T
    A[n + p:, n + p:] = np.diag(fault_damping)
    rhs = np.zeros(n + p + m)
    rhs[:n] = v
    sol = _solve(A, rhs)
    return DriftSolution(w=sol[:n], c_free=sol[n:n + p], c_fault=sol[n + p:], scale=scale)


def _solve(A: FloatArray, rhs: FloatArray) -> FloatArray:
    """Direct (LU) solve like SciPy's RBF and pykrige; least squares only if A is singular.

    Kernel matrices of e.g. the cubic kernel span many orders of magnitude, so a least-squares
    solve with its default cutoff would drop meaningful small singular values.
    """
    try:
        with warnings.catch_warnings():
            # same matrices as SciPy's RBF solves silently (kernel entries span many magnitudes)
            warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
            sol = scipy.linalg.solve(A, rhs, check_finite=False)
        if np.all(np.isfinite(sol)):
            return sol
    except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
        pass
    logger.debug("Fault drift: singular system, solving by least squares.")
    return np.linalg.lstsq(A, rhs, rcond=None)[0]


@dataclass
class DiscreteDriftSolution:
    """Solution of a discrete (LoopStructural) least-squares system with fault drift columns.

    The field at x is the discrete field of the node values ``u`` plus ``f(x)ᵀ c_fault``.
    """
    u: FloatArray
    c_fault: FloatArray
    noise_variance: float


def solve_discrete_with_fault_drift(
        A,
        b: FloatArray,
        nodes: FloatArray,
        terms: FaultDriftTerms,
        rtol: float = 1e-8,
        maxiter: int = 20000,
) -> DiscreteDriftSolution:
    """
    Solve the least-squares system of a discrete interpolator (LoopStructural FDI, PLI) with fault columns.

    ``A`` (rows: data and smoothness constraints, columns: the support nodes) and ``b`` are the
    system as LoopStructural assembles it, without column scaling. Each row is a linear functional
    of the field: a value or gradient at a data point, or a second derivative for the smoothness.
    The fault column of a row is that functional applied to the fault term, with the fault sides
    held at the location of the row: ``A_r · (s_j(row) · [1, x', y', z'](nodes))``. This needs no
    knowledge of how the rows are ordered or weighted:

    - value rows get ``s_j`` (times the slope coordinates), as the field's value would,
    - gradient rows get 0 for the constant offset and the gradient of the slope terms,
    - smoothness rows get 0 (a second derivative of a linear function is 0), so the offset is not
      smoothed away and the field of each block stays smooth across the fault.

    The location of a row is the centroid of its nodes weighted by ``|A_r|`` (exact for value rows:
    the interpolation weights reproduce linear functions).

    The slope terms (``DAMPED_LINEAR``) get the penalty ``σ² / prior²``, with ``σ²`` the misfit per
    data row of the fit without fault columns: the least-squares counterpart of the kriging
    damping (Gaussian prior on the slopes, noise variance estimated from the data).

    Solved by conjugate gradients on the normal equations with a Jacobi preconditioner.
    """
    A = scipy.sparse.csr_matrix(A)
    b = np.asarray(b, dtype=np.float64)
    nodes = np.asarray(nodes, dtype=np.float64).reshape(-1, 3)
    if A.shape[1] != len(nodes):
        raise ValueError(f"System has {A.shape[1]} columns but the support {len(nodes)} nodes.")

    # where each row acts: |A_r|-weighted centroid of its nodes
    abs_a = abs(A)
    weight = np.asarray(abs_a.sum(axis=1)).ravel()
    centroids = (abs_a @ nodes) / np.maximum(weight, 1e-300)[:, None]
    sides = terms.sides(centroids)                                         # (rows, faults)
    on_constant = A @ np.ones(len(nodes))
    on_linear = A @ terms.scaled_coordinates(nodes)                        # (rows, 3)
    cols = []
    for j in range(len(terms.faults)):
        s = sides[:, j]
        cols.append(s * on_constant)
        if terms.mode == FaultOffsetMode.DAMPED_LINEAR:
            cols.extend([s * on_linear[:, 0], s * on_linear[:, 1], s * on_linear[:, 2]])
    Fc = np.column_stack(cols) if cols else np.empty((A.shape[0], 0))
    m = Fc.shape[1]

    AtA = (A.T @ A).tocsr()
    Atb = A.T @ b

    def cg(N, rhs, x0=None):
        diag = N.diagonal().copy()
        diag[diag == 0] = 1.0
        x, info = scipy.sparse.linalg.cg(N, rhs, x0=x0, rtol=rtol, maxiter=maxiter,
                                         M=scipy.sparse.diags(1.0 / diag))
        if info != 0:
            logger.warning("Fault drift (LoopStructural): conjugate gradients did not converge (info %d).", info)
        return x

    damping = -terms.damping()                                             # 1/prior² on slopes, else 0
    noise_variance = 1.0
    u0 = None
    if np.any(damping != 0):
        u0 = cg(AtA, Atb)
        # data rows: those that see a constant or a linear function (smoothness rows do not,
        # neither do LoopStructural's tiny ridge rows)
        sees = np.abs(on_constant) + np.abs(on_linear).sum(axis=1)
        n_data = int(np.count_nonzero(sees > 1e-6 * max(float(sees.max()), 1e-300)))
        misfit = float(np.sum((A @ u0 - b) ** 2)) / max(n_data, 1)
        if np.isfinite(misfit) and misfit > 1e-12:
            noise_variance = misfit
    if m == 0:
        return DiscreteDriftSolution(u=u0 if u0 is not None else cg(AtA, Atb), c_fault=np.zeros(0),
                                     noise_variance=noise_variance)

    AtF = scipy.sparse.csr_matrix(A.T @ Fc)
    FtF = scipy.sparse.csr_matrix(Fc.T @ Fc + np.diag(noise_variance * damping))
    N = scipy.sparse.bmat([[AtA, AtF], [AtF.T, FtF]]).tocsr()
    x0 = None if u0 is None else np.r_[u0, np.zeros(m)]
    x = cg(N, np.r_[Atb, Fc.T @ b], x0)
    return DiscreteDriftSolution(u=x[:-m], c_fault=x[-m:], noise_variance=noise_variance)


# Throws are measured only where the layers dip less than this (in degrees): in steeper layers a
# horizon has no well-defined vertical separation.
THROW_MAX_LAYER_DIP: float = 80.0

# Throws are measured where a horizon meets the fault: at points on the fault whose field is within
# this fraction of the surface spacing of a horizon's isovalue.
HORIZON_TOLERANCE: float = 0.25


def summarize_offsets(
        terms: FaultDriftTerms,
        fault_band_points: Dict[str, FloatArray],
        field: Callable[[FloatArray, Sequence[float]], FloatArray],
        spacing: Tuple[float, float, float],
        isovalues: Optional[Sequence[float]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Offsets of each fault, in scalar value units and as throw in model units (those of the coordinates).

    The offset of fault ``j`` at a point is the jump of the fitted field across it:
    ``field(x, sides with j = 1) - field(x, all sides 0)``, in the units of the stored field (for
    every method, including a rescaled one).

    The throw is the vertical separation of a horizon at the fault: ``|offset| / |∂φ/∂z|``, with
    ``φ`` the field with all sides 0 (smooth across the faults), by central differences. It is
    measured only at points on the fault

    - where a horizon of the group meets the fault (field within ``HORIZON_TOLERANCE`` surface
      spacings of one of the ``isovalues``); if no horizon meets the fault, anywhere within the
      range of the group's surfaces (plus half a spacing). Elsewhere, e.g. where the group is
      eroded, the field is extrapolated and its gradient is not that of the layers; and the
      linear continuation of each block's field across the fault is best near its data;
    - where the layers dip less than ``THROW_MAX_LAYER_DIP``.

    Without such points only the offset is reported. In folded layers along an inclined fault
    the vertical separation changes along the fault, so the range can be wide.

    Parameters
    ----------
    terms : the group's fault drift terms.
    fault_band_points : per fault name, points next to the fault surface, shape (M, 3).
    field : callable(xyz, fixed_sides) -> fitted field values with the fault sides held fixed.
    spacing : grid spacing, used as the finite-difference step.
    isovalues : the scalar values of the group's surfaces (None: no range limit).

    Returns
    -------
    dict
        Per fault: ``offset_value`` (offset at the model centre, value units), and, if there
        are points to measure at, ``throw_min``, ``throw_median``, ``throw_max``.
    """
    n = len(terms.faults)
    zero = [0.0] * n
    centre = np.array([[(terms.extent[0] + terms.extent[1]) / 2, (terms.extent[2] + terms.extent[3]) / 2,
                        (terms.extent[4] + terms.extent[5]) / 2]])
    if isovalues is not None and len(isovalues):
        iso = np.sort(np.asarray(list(isovalues), dtype=np.float64))
        step = float(np.min(np.diff(iso))) if len(iso) > 1 else 1.0
        value_range = (iso[0] - 0.5 * step, iso[-1] + 0.5 * step)
    else:
        iso, step, value_range = None, 1.0, (-np.inf, np.inf)
    min_vertical = np.cos(np.radians(THROW_MAX_LAYER_DIP))
    summary: Dict[str, Dict[str, float]] = {}
    for j, name in enumerate(terms.fault_names):
        on = [1.0 if k == j else 0.0 for k in range(n)]
        offset = lambda xyz: field(xyz, on) - field(xyz, zero)  # noqa: E731
        entry: Dict[str, float] = {"offset_value": float(offset(centre)[0])}
        pts = fault_band_points.get(name)
        if pts is not None and len(pts):
            pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            values = field(pts, zero)
            in_range = (values >= value_range[0]) & (values <= value_range[1])
            if iso is not None:
                # where a horizon meets the fault; else anywhere in the group's range
                near = np.min(np.abs(values[:, None] - iso[None, :]), axis=1) <= HORIZON_TOLERANCE * step
                pts = pts[near] if near.any() else pts[in_range]
            else:
                pts = pts[in_range]
        if pts is not None and len(pts):
            offs = offset(pts)
            grad = np.zeros((len(pts), 3))
            for axis in range(3):
                h = np.zeros(3)
                h[axis] = spacing[axis]
                grad[:, axis] = (field(pts + h, zero) - field(pts - h, zero)) / (2 * spacing[axis])
            gnorm = np.linalg.norm(grad, axis=1)
            vertical = np.abs(grad[:, 2])
            ok = (gnorm > 1e-12) & (vertical >= min_vertical * gnorm)
            if ok.any():
                throw = np.abs(offs[ok]) / vertical[ok]
                entry.update(throw_min=float(np.min(throw)), throw_median=float(np.median(throw)),
                             throw_max=float(np.max(throw)))
        summary[name] = entry
    return summary


def estimable_fault_indices(terms: FaultDriftTerms, xyz: FloatArray) -> List[int]:
    """
    Indices of the faults whose offset the surface points ``xyz`` of a group can determine.

    An offset is estimated from the difference between the data on the two sides of a fault. If
    all points lie on one side, the fault's side column is constant over the data, the same as the
    constant term of the interpolation, and the offset is undetermined: a kernel system becomes
    singular (and its least-squares fallback also spoils the other offsets), and a damped discrete
    system returns an arbitrary value that shifts the whole block beyond the fault. The same holds
    for a fault that separates the data exactly like another fault. A fault is kept if its side
    column adds to the rank of the constant column and the columns of the faults kept before it.
    """
    points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if not len(terms.faults) or not len(points):
        return []
    sides = terms.sides(points)
    basis = np.ones((len(points), 1))
    kept: List[int] = []
    for j in range(sides.shape[1]):
        candidate = np.column_stack([basis, sides[:, j]])
        if np.linalg.matrix_rank(candidate) > basis.shape[1]:
            basis = candidate
            kept.append(j)
    return kept


# Entry of ``group.fault_offsets`` for a fault whose offset the group's data cannot determine.
NOT_ESTIMABLE_KEY: str = "not_estimable"


def restrict_to_estimable_faults(drift_faults: list, terms: FaultDriftTerms, xyz: FloatArray,
                                 group_name: str) -> Tuple[list, FaultDriftTerms, Dict[str, Dict[str, float]]]:
    """
    Drop the faults whose offset the group's surface points cannot determine
    (:func:`estimable_fault_indices`).

    Returns the remaining faults, their terms, and the ``fault_offsets`` entries of the dropped
    faults (offset 0). Across a dropped fault the group's field continues without an offset. Every
    dropped fault is reported as a warning.
    """
    kept = estimable_fault_indices(terms, xyz)
    if len(kept) == len(drift_faults):
        return drift_faults, terms, {}
    points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    sides = terms.sides(points) if len(points) else np.empty((0, len(drift_faults)))
    dropped: Dict[str, Dict[str, float]] = {}
    for j, fault in enumerate(drift_faults):
        if j in kept:
            continue
        n_pos = int(sides[:, j].sum()) if len(points) else 0
        n_short = min(n_pos, len(points) - n_pos)
        if n_short == 0:
            reason = "all surface points of the group lie on one side of the fault"
        else:
            reason = "the surface points of the group are split by this fault exactly as by another fault"
        logger.warning("Group '%s', fault '%s': no offset estimated, because %s. The layers continue across "
                       "this fault without an offset.", group_name, terms.faults[j].name, reason)
        dropped[terms.faults[j].name] = {"offset_value": 0.0, NOT_ESTIMABLE_KEY: 1.0}
    remaining = [drift_faults[j] for j in kept]
    restricted = FaultDriftTerms(faults=[terms.faults[j] for j in kept], mode=terms.mode, extent=terms.extent,
                                 slope_prior=terms.slope_prior)
    return remaining, restricted, dropped


def drift_faults_for_group(frame, group_idx: int) -> list:
    """
    Faults whose offset enters the interpolation of a group as fault drift terms.

    Empty with ``FaultOffsetMode.SEPARATE_DOMAINS`` or without a fault model; otherwise the faults
    active for the group (``group_idx >= fault_activity[fault]``). Faults that stop below the group
    are not included: across them the group is continuous (domains merged), as in strict mode.
    """
    ff = frame.fault_frame
    if frame.fault_offset_mode == FaultOffsetMode.SEPARATE_DOMAINS or ff is None or frame.fault_activity is None:
        return []
    return [f for f in ff.fault_elements if group_idx >= frame.fault_activity[f.name]]


def check_fault_offset_mode(frame, warn: bool = True) -> None:
    """
    Check ``frame.fault_offset_mode`` before a model is computed.

    The frame does not validate assignments, so a plain string is accepted there: a valid one
    (e.g. ``"constant_offset"``) is converted to the enum, anything else raises a ``ValueError``
    that lists the options. With ``warn``, an offset option that has no effect (no fault model,
    or no group cut by an active fault) is reported as a warning.
    """
    mode = frame.fault_offset_mode
    if not isinstance(mode, FaultOffsetMode):
        try:
            mode = FaultOffsetMode(mode)
        except ValueError:
            options = ", ".join(f"'{m.value}'" for m in FaultOffsetMode)
            raise ValueError(f"Unknown fault offset {mode!r}. Use one of {options} "
                             f"(or FaultOffsetMode.SEPARATE_DOMAINS, .CONSTANT, .DAMPED_LINEAR).") from None
        frame.fault_offset_mode = mode
    if not warn or mode == FaultOffsetMode.SEPARATE_DOMAINS:
        return
    if frame.fault_frame is None:
        logger.warning("Fault offset '%s' has no effect: the model has no fault model. Every group is "
                       "interpolated as one block, as with 'separate_domains'.", mode.value)
        return
    if not any(drift_faults_for_group(frame, i) for i in range(len(frame.structural_groups))):
        logger.warning("Fault offset '%s' has no effect: no group is cut by an active fault (see the fault "
                       "activity). The model is the same as with 'separate_domains'.", mode.value)


def log_fault_offsets(group) -> None:
    """Log the estimated throws of a group (``group.fault_offsets``), in model units."""
    for name, entry in (group.fault_offsets or {}).items():
        if entry.get(NOT_ESTIMABLE_KEY):
            continue  # already reported as a warning
        if "throw_median" in entry:
            logger.info("Group '%s', fault '%s': throw about %.3g model units (%.3g to %.3g along the fault).",
                        group.name, name, entry["throw_median"], entry["throw_min"], entry["throw_max"])
        else:
            logger.info("Group '%s', fault '%s': throw not measured (no horizon of the group meets the fault).",
                        group.name, name)
