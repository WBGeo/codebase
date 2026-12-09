"""
Radial Basis Function (RBF) interpolation for a single structural group.

This module provides a pure interpolator function that:
- derives strictly increasing scalar values per element (oldest=1 .. youngest=n),
- fits an RBF interpolator to surface points,
- evaluates the scalar field on a regular grid,
and a fit-only variant (``fit_group_radial_basis_function``) that returns the
fitted field for evaluation at arbitrary points (octree grids).

No mutation of the passed `group` is performed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, TypeAlias, Union

import logging
import numpy as np
import numpy.typing as npt
import pandas as pd
import warnings
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import cdist

from core.structural_modeling_components.interpolator_functions.fitted_field import Extent6
from core.structural_modeling_components.interpolator_functions.interpolator_parameters import (
    RBF_KERNELS_USING_EPSILON,
)
from core.structural_modeling_components.interpolator_functions.minimum_data import (  # noqa: F401 (re-exported)
    PHANTOM_ELEMENT_NAME,
    POLYNOMIAL_TERMS_3D,
    add_phantom_element,
    points_support_polynomial,
)

if TYPE_CHECKING:
    from core.structural_modeling_components.interpolator_functions.fault_drift import FaultDriftTerms

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Type aliases (readability only)
# -----------------------------------------------------------------------------
FloatArray: TypeAlias = npt.NDArray[np.floating]
ScalarFieldAndValues: TypeAlias = Tuple[np.ndarray, Dict[str, float]]

# Polynomial degree SciPy adds to each kernel by default (`degree=None` means the
# kernel's minimum degree, at least 0). We keep SciPy's default: lowering it below
# the minimum makes the system not uniquely solvable for these kernels.
RBF_KERNEL_POLYNOMIAL_DEGREE: Dict[str, int] = {
    "thin_plate_spline": 1,
    "cubic": 1,
    "quintic": 2,
}

# Kernels that need only a constant polynomial term (degree 0), i.e. one point.
_RBF_KERNELS_FOR_FEW_POINTS = ("linear", "multiquadric")


def rbf_input_problem(points: FloatArray, kernel: str, neighbors: Optional[int] = None) -> Optional[str]:
    """
    Check whether RBF interpolation with `kernel` can be fitted to `points`.

    Kernels with a polynomial term (``thin_plate_spline`` and ``cubic``: a plane,
    ``quintic``: a curved surface) need at least as many points as the polynomial
    has terms (4 or 10), and the points must not all lie in one plane (or, for
    ``quintic``, on one simple curved surface). Otherwise SciPy fails with
    "At least N data points are required" or "Singular matrix".

    Parameters
    ----------
    points
        (N, 3) coordinates that go into the fit, including phantom points.
    kernel
        RBF kernel name.
    neighbors
        Number of nearest neighbours used per evaluation point, or None for all.

    Returns
    -------
    A description of the problem for the user, or None if the points are sufficient.
    """
    degree = RBF_KERNEL_POLYNOMIAL_DEGREE.get(kernel, 0)
    n_terms = POLYNOMIAL_TERMS_3D[degree]
    alternatives = " or ".join(f"'{k}'" for k in _RBF_KERNELS_FOR_FEW_POINTS)
    n_points = len(points)

    if n_points < n_terms:
        return (
            f"the kernel '{kernel}' needs at least {n_terms} surface points, "
            f"but only {n_points} are available. Add surface points, or choose the kernel "
            f"{alternatives}, which also work with fewer points."
        )
    if neighbors is not None and min(neighbors, n_points) < n_terms:
        return (
            f"the kernel '{kernel}' needs at least {n_terms} neighbours, "
            f"but 'neighbors' is set to {neighbors}. Increase 'neighbors' or leave it empty."
        )
    if not points_support_polynomial(points, degree):
        shape = "in one plane" if degree == 1 else "on one plane or one simple curved surface"
        return (
            f"all {n_points} surface points lie {shape}, so the kernel '{kernel}' cannot be "
            f"fitted. Add surface points outside this plane, or choose the kernel {alternatives}."
        )
    return None


def interpolate_group_radial_basis_function(
    *,
    group: Any,  # expected: StructuralGroup-like (group.name, group.structural_elements, group.get_interpolation_params())
    grid: Any,  # expected: RegularGrid-like (grid.resolution and either grid.grid_coordinates or grid.gridx/y/z)
    group_surface_points_df: pd.DataFrame,
    group_orientations_points_df: Optional[pd.DataFrame] = None,  # unused here
) -> ScalarFieldAndValues:
    """
    Radial Basis Function interpolation for a single structural group (pure).

    Parameters
    ----------
    group
        StructuralGroup-like object. Expected members:
        - `name: str`
        - `structural_elements: Sequence[... with .name]`
        - `get_interpolation_params() -> RBFParams-like` (kernel/smoothing/epsilon/neighbors)
    grid
        RegularGrid-like object providing:
        - `resolution: tuple[int, int, int]`
        - optionally `grid_coordinates: (N, 3) ndarray`
        - otherwise `grid.gridx`, `grid.gridy`, `grid.gridz` 1D coordinate arrays
    group_surface_points_df
        DataFrame of constraint points with columns ["X", "Y", "Z", "formation"].
    group_orientations_points_df
        Optional orientations DataFrame. Accepted for API consistency but not used.

    Returns
    -------
    scalar_field : np.ndarray
        Interpolated scalar field in ZYX shape (reshaped to `grid.resolution`, then
        transposed).
    scalar_values_by_element : dict[str, float]
        Mapping element_name -> scalar value. Values are strictly increasing from
        oldest=1 to youngest=n (group.structural_elements is assumed youngest->oldest,
        so reversed order is used here).

    Notes
    -----
    - Assigns strictly increasing scalar values: oldest = 1, youngest = n
    - Uses params from `group.get_interpolation_params()` (an RBFParams)
    - Does NOT mutate `group`
    """
    rbfi, scalar_values_by_element, axis_scaling = _fit_rbf(group, group_surface_points_df, group_orientations_points_df)

    # 6) evaluate on grid
    # Prefer a precomputed (N,3) array if the grid provides it; otherwise build from axes.
    if hasattr(grid, "grid_coordinates") and grid.grid_coordinates is not None:
        grid_points: FloatArray = grid.grid_coordinates
    else:
        gx, gy, gz = np.meshgrid(grid.gridx, grid.gridy, grid.gridz, indexing="ij")
        grid_points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    scalar_flat: FloatArray = rbfi(grid_points * axis_scaling)
    scalar_field = scalar_flat.reshape(tuple(grid.resolution)).T  # (nx, ny, nz)

    return scalar_field, scalar_values_by_element


class RBFFittedField:
    """
    A fitted RBF scalar field of one group, evaluable at any points (see ``FittedField``).

    Attributes:
        scalar_values: Element name -> isovalue, oldest = 1 .. youngest = n.
    """

    def __init__(self, interpolator: RBFInterpolator, scalar_values: Dict[str, float],
                 axis_scaling: Optional[FloatArray] = None) -> None:
        self._interpolator = interpolator
        self.scalar_values = scalar_values
        # vertical anisotropy: query points are stretched like the fitted points
        self._axis_scaling = np.ones(3) if axis_scaling is None else np.asarray(axis_scaling, dtype=np.float64)

    def evaluate(self, xyz: FloatArray) -> FloatArray:
        """Field values at points of shape ``(M, 3)``; returns shape ``(M,)``."""
        return self._interpolator(np.asarray(xyz, dtype=np.float64).reshape(-1, 3) * self._axis_scaling)


def fit_group_radial_basis_function(
    *,
    group: Any,  # expected: StructuralGroup-like (group.name, group.structural_elements, group.get_interpolation_params())
    extent: Optional[Extent6] = None,  # unused here: an RBF has no support mesh
    group_surface_points_df: pd.DataFrame,
    group_orientations_points_df: Optional[pd.DataFrame] = None,  # unused here
    fault_drift: Optional["FaultDriftTerms"] = None,
) -> Union[RBFFittedField, "DriftRBFFittedField"]:
    """
    Fit the RBF scalar field of a single structural group without evaluating it.

    Same inputs, checks, warnings and scalar values as
    :func:`interpolate_group_radial_basis_function`; evaluating the result at a
    regular grid's ``grid_coordinates`` gives that function's scalar field.

    Parameters
    ----------
    group
        StructuralGroup-like object, as for :func:`interpolate_group_radial_basis_function`.
    extent
        Accepted for the common ``fit_group_*`` interface; the RBF doesn't depend on it.
    group_surface_points_df
        DataFrame of constraint points with columns ["X", "Y", "Z", "formation"].
    group_orientations_points_df
        Optional orientations DataFrame. Accepted for API consistency but not used.

    fault_drift
        Optional fault offset terms (interpolation across the group's faults, see
        ``fault_drift.py``). The field is then solved densely over all points
        (``neighbors`` is not used) and returned as a :class:`DriftRBFFittedField`.

    Returns
    -------
    RBFFittedField or DriftRBFFittedField
        The fitted field and the element scalar values.
    """
    if fault_drift is not None:
        coords, vals, scalar_values_by_element, axis_scaling, params = _prepare_rbf(
            group, group_surface_points_df, group_orientations_points_df)
        if params.neighbors is not None and params.neighbors < len(coords):
            logger.info("Group '%s': RBF across faults uses all %d points (the moving window 'neighbors' "
                        "is not used with a fault offset).", group.name, len(coords))
        return DriftRBFFittedField(coords, vals, scalar_values_by_element, axis_scaling, params, fault_drift)
    rbfi, scalar_values_by_element, axis_scaling = _fit_rbf(group, group_surface_points_df, group_orientations_points_df)
    return RBFFittedField(rbfi, scalar_values_by_element, axis_scaling)


def _fit_rbf(
    group: Any,
    group_surface_points_df: pd.DataFrame,
    group_orientations_points_df: Optional[pd.DataFrame],
) -> Tuple[RBFInterpolator, Dict[str, float], FloatArray]:
    """Check the inputs, derive the element scalar values and fit the RBF (shared by both entry points).

    Returns the interpolator, the element scalar values and the axis scaling (vertical anisotropy) that
    query points must be multiplied with before evaluating the interpolator.
    """
    coords, vals, scalar_values_by_element, axis_scaling, params = _prepare_rbf(
        group, group_surface_points_df, group_orientations_points_df)

    # 5) fit RBF
    rbfi = RBFInterpolator(
        coords,
        vals,
        kernel=params.kernel,
        smoothing=params.smoothing,
        # scale-invariant kernels are evaluated without the shape parameter
        epsilon=params.epsilon if params.kernel in RBF_KERNELS_USING_EPSILON else None,
        neighbors=params.neighbors,  # None => all points
    )
    return rbfi, scalar_values_by_element, axis_scaling


def _prepare_rbf(
    group: Any,
    group_surface_points_df: pd.DataFrame,
    group_orientations_points_df: Optional[pd.DataFrame],
) -> Tuple[FloatArray, FloatArray, Dict[str, float], FloatArray, Any]:
    """Check the inputs and derive the RBF data (shared by the SciPy and the fault-drift fit).

    Returns the point coordinates (already multiplied by the axis scaling), their scalar values, the
    element scalar values, the axis scaling and the group's interpolation parameters.
    """
    # Check if any surface points are provided
    if group_surface_points_df is None or group_surface_points_df.empty:
        raise ValueError(f"No surface points provided for group '{group.name}'")

    # Check if orientations are provided and warn that they will not be used
    if group_orientations_points_df is not None and not group_orientations_points_df.empty:
        warnings.warn(
            f"Orientations provided for group '{group.name}' will not be used in RBF interpolation",
            UserWarning,
        )

    # Check if there are at least two distinct elements in the group
    _phantom_name: Optional[str] = None
    if len(group.structural_elements) < 2:
        if len(group.structural_elements) == 1:
            _phantom_name = PHANTOM_ELEMENT_NAME
            group_surface_points_df, _shift = add_phantom_element(group_surface_points_df)
            warnings.warn(
                f"Group '{group.name}' has only one structural element. RBF interpolation "
                f"requires at least two. A phantom 'older' element has been synthesized by "
                f"shifting all points downward by {_shift:.4g} units (10%% of the point "
                f"cloud bounding-box diagonal). This approximation assumes sub-horizontal "
                f"layering and WILL produce incorrect results for steeply dipping or "
                f"overturned structures. Consider using FDI, PLI, UCK, or GeoINR instead.",
                UserWarning,
                stacklevel=3,
            )
        else:
            raise ValueError(
                f"Group '{group.name}' must contain at least two structural elements for RBF interpolation"
            )

    for col in ("X", "Y", "Z", "formation"):
        if col not in group_surface_points_df.columns:
            raise ValueError(f"Surface points for '{group.name}' missing column '{col}'")

    # 1) scalar values oldest->youngest = 1..n (groups list is youngest->oldest, so reverse)
    scalar_values_by_element: Dict[str, float] = {
        elem.name: float(i)
        for i, elem in enumerate(reversed(group.structural_elements), start=1)
    }
    if _phantom_name is not None:
        scalar_values_by_element[_phantom_name] = 0.0

    # 2) map formations -> scalar values
    vals: FloatArray = (
        group_surface_points_df["formation"]
        .map(scalar_values_by_element)
        .astype(float)
        .to_numpy()
    )
    if _phantom_name is not None:
        scalar_values_by_element.pop(_phantom_name)

    # 3) coordinates of control points
    coords: FloatArray = group_surface_points_df[["X", "Y", "Z"]].to_numpy(dtype=float)

    # 4) parameters (RBFParams-like object)
    params = group.get_interpolation_params()

    # Vertical anisotropy: stretch z of points and grid alike (1.0 = isotropic)
    z_scaling = float(getattr(params, "anisotropy_scaling_z", 1.0))
    axis_scaling = np.array([1.0, 1.0, z_scaling])
    coords = coords * axis_scaling
    return coords, vals, scalar_values_by_element, axis_scaling, params


# --- Fault drift: own dense RBF solve (SciPy's RBFInterpolator takes no extra drift columns) ---------

# SciPy's kernels as functions of r = epsilon * distance (scipy.interpolate.RBFInterpolator docs).
_RBF_KERNEL_FUNCTIONS: Dict[str, Any] = {
    "linear": lambda r: -r,
    "thin_plate_spline": lambda r: np.where(r > 0, r ** 2 * np.log(np.where(r > 0, r, 1.0)), 0.0),
    "cubic": lambda r: r ** 3,
    "quintic": lambda r: -r ** 5,
    "multiquadric": lambda r: -np.sqrt(r ** 2 + 1.0),
    "inverse_multiquadric": lambda r: 1.0 / np.sqrt(r ** 2 + 1.0),
    "inverse_quadratic": lambda r: 1.0 / (r ** 2 + 1.0),
    "gaussian": lambda r: np.exp(-r ** 2),
}


def _monomial_powers(degree: int) -> FloatArray:
    """Exponents (px, py, pz) of all 3D monomials up to ``degree`` (none for degree < 0)."""
    if degree < 0:
        return np.empty((0, 3), dtype=int)
    return np.array([(i, j, k) for total in range(degree + 1)
                     for i in range(total + 1) for j in range(total + 1 - i) for k in [total - i - j]], dtype=int)


class DriftRBFFittedField:
    """
    An RBF scalar field fitted with fault offset terms (see ``fault_drift.py``), evaluable anywhere.

    Same kernel, shape parameter, smoothing and polynomial degree as SciPy's ``RBFInterpolator``
    (the polynomial in shifted and scaled coordinates, as SciPy does); the fault columns join the
    polynomial block. Always uses all points (no ``neighbors``).

    Attributes:
        scalar_values: Element name -> isovalue, oldest = 1 .. youngest = n.
        fault_drift: The fault offset terms.
    """

    _CHUNK_ENTRIES: int = 10_000_000

    def __init__(self, coords: FloatArray, vals: FloatArray, scalar_values: Dict[str, float],
                 axis_scaling: FloatArray, params: Any, fault_drift: "FaultDriftTerms") -> None:
        from core.structural_modeling_components.interpolator_functions.fault_drift import solve_with_fault_drift
        self.scalar_values = scalar_values
        self.fault_drift = fault_drift
        self._axis_scaling = np.asarray(axis_scaling, dtype=np.float64)
        self._y = np.asarray(coords, dtype=np.float64)
        kernel_name = str(getattr(params.kernel, "value", params.kernel))  # RBFKernel or plain string
        self._kernel = _RBF_KERNEL_FUNCTIONS[kernel_name]
        self._epsilon = float(params.epsilon) if kernel_name in RBF_KERNELS_USING_EPSILON else 1.0
        self._powers = _monomial_powers(RBF_KERNEL_POLYNOMIAL_DEGREE.get(kernel_name, 0))
        lo, hi = self._y.min(axis=0), self._y.max(axis=0)
        self._shift = (lo + hi) / 2.0
        half = (hi - lo) / 2.0
        self._scale = np.where(half > 0, half, 1.0)

        K = self._kernel(self._epsilon * cdist(self._y, self._y)) + float(params.smoothing) * np.eye(len(self._y))
        original_xyz = self._y / self._axis_scaling
        self._solution = solve_with_fault_drift(
            kernel_matrix=K,
            free_columns=self._polynomial(self._y),
            values=vals,
            fault_columns=fault_drift.columns(original_xyz),
            fault_damping=fault_drift.damping(),
        )

    @property
    def fault_coefficients(self) -> FloatArray:
        return self._solution.c_fault

    def _polynomial(self, q: FloatArray) -> FloatArray:
        u = (q - self._shift) / self._scale
        return np.prod(u[:, None, :] ** self._powers[None, :, :], axis=2)

    def evaluate(self, xyz: FloatArray, fixed_sides: Optional[Sequence[float]] = None) -> FloatArray:
        """Field values at points of shape ``(M, 3)``; ``fixed_sides`` holds every fault side constant."""
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        q = xyz * self._axis_scaling
        sol = self._solution
        out = np.empty(len(xyz))
        chunk = max(1, self._CHUNK_ENTRIES // max(len(self._y), 1))
        for start in range(0, len(xyz), chunk):
            qc = q[start:start + chunk]
            value = sol.scale * (self._kernel(self._epsilon * cdist(qc, self._y)) @ sol.w)
            value += self._polynomial(qc) @ sol.c_free
            value += self.fault_drift.columns(xyz[start:start + chunk], fixed_sides) @ sol.c_fault
            out[start:start + chunk] = value
        return out
