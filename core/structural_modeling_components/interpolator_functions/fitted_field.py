"""
Fitted scalar fields: an interpolator fitted once and evaluated at any points.

The regular-grid pipeline fits and evaluates in one call (``interpolate_group_*``).
Adaptive grids evaluate the same field many times at points that are only known
during refinement, so they use ``fit_group_*`` functions that return a
:class:`FittedField` instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Protocol, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
import scipy.linalg
from pykrige.core import _adjust_for_anisotropy
from pykrige.ok3d import OrdinaryKriging3D
from pykrige.uk3d import UniversalKriging3D
from scipy.spatial.distance import cdist

if TYPE_CHECKING:
    from core.structural_modeling_components.interpolator_functions.fault_drift import (
        DriftSolution,
        FaultDriftTerms,
    )

FloatArray = npt.NDArray[np.floating]
Extent6 = Tuple[float, float, float, float, float, float]

# Relative tolerance within which a field value counts as its isovalue (snap_to_isovalues).
# Group fields have their isovalues at 1..n, about 0.1 apart per finest cell, and
# rounding errors near 1e-15, so this is far above rounding and far below a cell.
ISOVALUE_SNAP: float = 1e-9


def snap_to_isovalues(values: FloatArray, isovalues: Iterable[float]) -> npt.NDArray[np.float64]:
    """
    The values, with those within ``ISOVALUE_SNAP * max(1, |isovalue|)`` of an isovalue set to it.

    A surface that runs exactly through sample points (e.g. a flat horizon at a
    round depth on a plane of octree cell corners or regular cell centers) has
    the isovalue there only up to rounding, and the sign of that rounding error
    decides point by point which side of the surface they are on: the dual
    contouring of the octree scrambled such surfaces, and lithology ids along
    them were noise. Snapped values equal the isovalue, so ``>=`` puts all of
    them on one side. Both grid types snap, so they decide such ties alike.

    Args:
        values: Field values, any shape; not changed.
        isovalues: The isovalues to snap to.

    Returns:
        A float64 copy of ``values`` with the snapped entries.
    """
    snapped = np.array(values, dtype=np.float64)
    for iso in isovalues:
        close = np.abs(snapped - iso) <= ISOVALUE_SNAP * max(1.0, abs(float(iso)))
        snapped[close] = iso
    return snapped


class FittedField(Protocol):
    """
    A scalar field fitted to the data of one structural group.

    Attributes:
        scalar_values: Isovalue of each structural element of the group,
            ``element name -> value``, as the matching ``interpolate_group_*``
            function returns them.
    """

    scalar_values: Dict[str, float]

    def evaluate(self, xyz: FloatArray) -> FloatArray:
        """
        Field values at points.

        Args:
            xyz: Point coordinates, shape ``(M, 3)``.

        Returns:
            Values of shape ``(M,)``.
        """
        ...


# Shift, relative to the points' coordinate size, for LoopStructural points that evaluate
# to NaN (see evaluate_loopstructural_feature): far above rounding, far below any cell.
LOOPSTRUCTURAL_NAN_NUDGE: float = 1e-9

# Direction of that shift: no two components in a simple ratio, so a point shifted
# off one face of the support mesh does not land on another (axis-aligned or diagonal).
_NUDGE_DIRECTION: npt.NDArray[np.float64] = np.array([1.0, 0.7548776662, 0.5698402910])


def evaluate_loopstructural_feature(model: Any, feature_name: str, points: FloatArray, scale: bool) -> FloatArray:
    """
    A LoopStructural feature's values at points, without the NaNs at support mesh faces.

    LoopStructural's PLI returns NaN for points that lie exactly on a face of its
    tetrahedral support mesh, which happens when a grid's cell centers line up
    with the mesh (e.g. model 2 with fault-domain components fitted over their
    bounding box plus margin). Those points are evaluated again, shifted by
    ``LOOPSTRUCTURAL_NAN_NUDGE`` times the coordinate size along a fixed
    direction, then along the opposite one; points still NaN (outside the mesh)
    stay NaN.

    Args:
        model: The fitted ``GeologicalModel``.
        feature_name: Name of the feature to evaluate.
        points: Point coordinates, shape ``(M, 3)``.
        scale: Passed on to ``evaluate_feature_value``.

    Returns:
        Values of shape ``(M,)``.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    values = np.asarray(model.evaluate_feature_value(feature_name, points, scale=scale), dtype=np.float64).reshape(-1)
    nan = np.flatnonzero(np.isnan(values))
    if nan.size:
        step = LOOPSTRUCTURAL_NAN_NUDGE * max(1.0, float(np.abs(points).max())) * _NUDGE_DIRECTION
        for shift in (step, -step):
            values[nan] = np.asarray(
                model.evaluate_feature_value(feature_name, points[nan] + shift, scale=scale),
                dtype=np.float64).reshape(-1)
            nan = nan[np.isnan(values[nan])]
            if nan.size == 0:
                break
    return values


class LoopStructuralFittedField:
    """
    A foliation of a fitted LoopStructural ``GeologicalModel`` (FDI, PLI), evaluable anywhere.

    With ``fault_drift`` (FDI only) the feature holds the smooth part of the field and the fault
    offset terms are added on evaluation (see ``fault_drift.solve_discrete_with_fault_drift``).

    Attributes:
        scalar_values: Element name -> isovalue, oldest = 1 .. youngest = n.
        fault_drift: The fault offset terms, or None.
    """

    def __init__(self, model: Any, feature_name: str, scale: bool, scalar_values: Dict[str, float],
                 fault_drift: Optional["FaultDriftTerms"] = None,
                 fault_coefficients: Optional[FloatArray] = None) -> None:
        self._model = model
        self._feature_name = feature_name
        self._scale = scale
        self.scalar_values = scalar_values
        self.fault_drift = fault_drift
        self._fault_coefficients = None if fault_coefficients is None else np.asarray(fault_coefficients, dtype=np.float64)

    @property
    def fault_coefficients(self) -> Optional[FloatArray]:
        """Fitted coefficients of the fault drift columns, or None without a fault drift."""
        return self._fault_coefficients

    def evaluate(self, xyz: FloatArray, fixed_sides: Optional[Sequence[float]] = None) -> FloatArray:
        """
        Feature values at points of shape ``(M, 3)``; returns shape ``(M,)``.

        ``fixed_sides`` (fault drift only): one value per fault (0 or 1) that replaces the
        fault's side function, e.g. to continue one fault block's field across its faults.
        """
        if fixed_sides is not None and self.fault_drift is None:
            raise ValueError("fixed_sides needs a field fitted with a fault drift.")
        values = evaluate_loopstructural_feature(self._model, self._feature_name, xyz, self._scale)
        if self.fault_drift is not None and self.fault_drift.n_columns:
            values = values + self.fault_drift.columns(xyz, fixed_sides) @ self._fault_coefficients
        return values


def fit_loopstructural_with_fault_drift(
        model: Any,
        feature_name: str,
        scalar_values: Dict[str, float],
        fault_drift: "FaultDriftTerms",
) -> LoopStructuralFittedField:
    """
    Solve a LoopStructural foliation (FDI or PLI, not yet built) with fault offset columns.

    LoopStructural assembles its least-squares system as usual; its custom-solver hook hands the
    system to ``fault_drift.solve_discrete_with_fault_drift``, which adds the fault columns and
    returns the node values (LoopStructural stores them as the feature's field) and the fault
    coefficients (added on evaluation by the returned field).

    - LoopStructural's column scaling is switched off for this solve: the fault columns are built
      from the unscaled rows, and the solver preconditions the system itself.
    - The support is (re)built just before the solve, so its nodes are read inside the hook. They
      are in LoopStructural's internal coordinates (shifted and scaled); the fault terms are placed
      in model coordinates.
    """
    import logging

    from LoopStructural.interpolators import DiscreteInterpolator

    from core.structural_modeling_components.interpolator_functions.fault_drift import (
        solve_discrete_with_fault_drift,
    )

    builder = model[feature_name].builder
    interpolator = builder.interpolator
    interpolator.apply_scaling_matrix = False
    solution: Dict[str, FloatArray] = {}

    def solver(A, b):
        nodes = model.bounding_box.reproject(np.asarray(interpolator.support.nodes, dtype=np.float64))
        result = solve_discrete_with_fault_drift(A, b, nodes, fault_drift)
        solution["c"] = result.c_fault
        return result.u

    builder.build_arguments["solver"] = solver
    # LoopStructural warns "Using custom solver" on every such solve; here that is intended.
    ls_logger = logging.getLogger(DiscreteInterpolator.__module__)
    level = ls_logger.level
    ls_logger.setLevel(logging.ERROR)
    try:
        builder.up_to_date()                  # runs the solve now, so the coefficients exist
    finally:
        ls_logger.setLevel(level)
    if "c" not in solution:
        raise RuntimeError(f"Fault offsets: LoopStructural did not solve '{feature_name}'.")
    return LoopStructuralFittedField(model, feature_name, True, scalar_values,
                                     fault_drift=fault_drift, fault_coefficients=solution["c"])


class KrigingFittedField:
    """
    A fitted pykrige ``OrdinaryKriging3D`` or ``UniversalKriging3D``, evaluable anywhere.

    The kriging estimate at a point x is ``b(x)ᵀ A⁻¹ r``, with ``A`` the kriging
    matrix, ``r`` the data values padded with zeros for the drift and unbiasedness
    rows, and ``b(x)`` the variogram to the data plus the drift terms at x. The
    weights ``A⁻¹ r`` don't depend on x, so they are solved once here ("dual
    kriging") and each point costs one dot product over the data, instead of the
    full per-point solve pykrige's ``execute`` does to also return the variance.
    The estimate equals ``execute``'s up to rounding.

    With a moving neighbourhood (``n_closest_points``) the weights differ per
    point, so those fields are evaluated with pykrige's own loop backend.

    With ``fault_drift`` the kriging system gets the fault offset terms as extra
    drift columns (see ``fault_drift.py``); this needs all points (no moving
    neighbourhood). ``evaluate(xyz, fixed_sides)`` can then hold every fault side
    at a constant, which gives the field of one fault block continued across its
    faults.

    Attributes:
        scalar_values: Element name -> isovalue, oldest = 1 .. youngest = n.
        fault_drift: The fault offset terms, or None.
    """

    # Evaluation points per chunk, bounded so the (points x data) distance matrix stays small.
    _CHUNK_ENTRIES: int = 10_000_000

    def __init__(
            self,
            kriging: Union[OrdinaryKriging3D, UniversalKriging3D],
            scalar_values: Dict[str, float],
            n_closest_points: Union[int, None] = None,
            fault_drift: Optional["FaultDriftTerms"] = None,
    ) -> None:
        if isinstance(kriging, UniversalKriging3D) and (kriging.specified_drift or kriging.functional_drift):
            raise NotImplementedError("Only the 'regional_linear' drift is supported for evaluation at points.")
        if fault_drift is not None and n_closest_points is not None:
            raise ValueError("A fault drift needs all points: n_closest_points must be None.")
        self._kriging = kriging
        self._n_closest_points = n_closest_points
        self.scalar_values = scalar_values
        self.fault_drift = fault_drift
        self._regional_linear = isinstance(kriging, UniversalKriging3D) and kriging.regional_linear_drift
        self._data = np.column_stack((kriging.X_ADJUSTED, kriging.Y_ADJUSTED, kriging.Z_ADJUSTED))
        self._drift_solution: Optional["DriftSolution"] = None
        self._weights = None if n_closest_points is not None else self._dual_weights()

    @property
    def fault_coefficients(self) -> Optional[FloatArray]:
        """Fitted coefficients of the fault drift columns, or None without a fault drift."""
        return None if self._drift_solution is None else self._drift_solution.c_fault

    def _kriging_matrix(self) -> FloatArray:
        k = self._kriging
        n = self._data.shape[0]
        if isinstance(k, UniversalKriging3D):
            n_withdrifts = n + (3 if self._regional_linear else 0)
            return k._get_kriging_matrix(n, n_withdrifts)
        return k._get_kriging_matrix(n)

    def _dual_weights(self) -> FloatArray:
        """Solve ``A w = r`` once for the data, drift and unbiasedness weights."""
        k = self._kriging
        n = self._data.shape[0]
        a = self._kriging_matrix()
        if self.fault_drift is not None:
            from core.structural_modeling_components.interpolator_functions.fault_drift import solve_with_fault_drift
            data_orig = np.column_stack((k.X_ORIG, k.Y_ORIG, k.Z_ORIG))
            self._drift_solution = solve_with_fault_drift(
                kernel_matrix=a[:n, :n],
                free_columns=a[:n, n:],
                values=k.VALUES,
                fault_columns=self.fault_drift.columns(data_orig),
                fault_damping=self.fault_drift.damping(),
            )
            sol = self._drift_solution
            return np.r_[sol.scale * sol.w, sol.c_free]
        rhs = np.zeros(a.shape[0])
        rhs[:n] = k.VALUES
        if k.pseudo_inv:
            from pykrige.core import P_INV
            return P_INV[k.pseudo_inv_type](a) @ rhs
        return scipy.linalg.solve(a, rhs)

    def evaluate(self, xyz: FloatArray, fixed_sides: Optional[Sequence[float]] = None) -> FloatArray:
        """
        Kriging estimate at points of shape ``(M, 3)``; returns shape ``(M,)``.

        ``fixed_sides`` (fault drift only): one value per fault (0 or 1) that replaces the
        fault's side function, e.g. to continue one fault block's field across its faults.
        """
        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if fixed_sides is not None and self.fault_drift is None:
            raise ValueError("fixed_sides needs a field fitted with a fault drift.")
        k = self._kriging
        if self._weights is None:
            values, _ = k.execute(
                "points", points[:, 0], points[:, 1], points[:, 2],
                backend="loop", n_closest_points=self._n_closest_points,
            )
            return np.asarray(values, dtype=np.float64)

        adjusted = _adjust_for_anisotropy(
            points.copy(),  # shifts its input in place
            [k.XCENTER, k.YCENTER, k.ZCENTER],
            [k.anisotropy_scaling_y, k.anisotropy_scaling_z],
            [k.anisotropy_angle_x, k.anisotropy_angle_y, k.anisotropy_angle_z],
        )
        n = self._data.shape[0]
        w_data, w_rest = self._weights[:n], self._weights[n:]
        out = np.empty(points.shape[0], dtype=np.float64)
        chunk = max(1, self._CHUNK_ENTRIES // max(n, 1))
        for start in range(0, points.shape[0], chunk):
            p = adjusted[start:start + chunk]
            d = cdist(p, self._data, "euclidean")
            b = -k.variogram_function(k.variogram_model_parameters, d)
            if k.exact_values:
                b[np.absolute(d) <= k.eps] = 0.0  # a point on a datum takes its value, as in execute
            value = b @ w_data
            i = 0
            if self._regional_linear:
                value += p @ w_rest[:3]
                i = 3
            value += w_rest[i]  # unbiasedness (Lagrange) term
            if self._drift_solution is not None:
                cols = self.fault_drift.columns(points[start:start + chunk], fixed_sides)
                value += cols @ self._drift_solution.c_fault
            out[start:start + chunk] = value
        return out
