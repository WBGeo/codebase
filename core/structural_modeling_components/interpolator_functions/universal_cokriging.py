"""
Universal Co-Kriging (via GemPy) interpolation for a single structural group.

This module provides a pure interpolator function that:
- builds GemPy SurfacePoints/Orientations tables from the given DataFrames,
- computes a GemPy model for a single series (the group),
- extracts the scalar field and per-surface scalar values,
- rescales the scalar field so that element isosurfaces map to 1..n.

Notes
-----
- The function does NOT mutate the passed `group`.
- `group.structural_elements` are assumed ordered youngest -> oldest (framework convention).
- The scalar field is returned in ZYX shape (reshaped to the grid resolution, then transposed).
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
import gempy as gp

from core.utility.dll_directory_guard import register_each_dll_directory_once

from core.structural_modeling_components.interpolator_functions.fitted_field import Extent6
from core.structural_modeling_components.structural_modeling_utility.surface_mesh_gradients import normalize_vectors

from core.structural_modeling_components.interpolator_functions.fault_drift import (
    FaultDriftTerms,
    solve_with_fault_drift,
)

# Windows: every GemPy computation re-registers numpy's DLL directory; without this guard
# long runs (ensembles, test sessions) fail with WinError 206 after ~430 computations.
register_each_dll_directory_once()

# -----------------------------------------------------------------------------
# Type aliases (readability only)
# -----------------------------------------------------------------------------
FloatArray: TypeAlias = npt.NDArray[np.floating]
ScalarFieldAndValues: TypeAlias = Tuple[np.ndarray, Dict[str, float]]


def uck_input_problem(surface_points_df: pd.DataFrame, element_names: Sequence[str]) -> Optional[str]:
    """
    Check whether Universal Co-Kriging can be fitted to the surface points of one group
    (in one fault domain).

    GemPy takes the value of each formation from that formation's own surface points,
    so every formation of the group needs at least one point. (Orientations are
    checked separately.)

    Returns a description of the problem for the user, or None if the points are sufficient.
    """
    present = set(surface_points_df["formation"].astype(str))
    missing = [name for name in element_names if name not in present]
    if not missing:
        return None
    listed = ", ".join(f"'{name}'" for name in missing)
    return (
        f"needs surface points of every formation of the group, but there are none of {listed}. "
        f"Add surface points of {'this formation' if len(missing) == 1 else 'these formations'} here, "
        f"or use another method."
    )


def interpolate_group_universal_cokriging(
    *,
    group: Any,  # expected: StructuralGroup-like (group.name, group.structural_elements with .name)
    grid: Any,  # expected: RegularGrid-like (grid.extent, grid.resolution)
    group_surface_points_df: pd.DataFrame,
    group_orientations_points_df: pd.DataFrame,
) -> ScalarFieldAndValues:
    """
    Universal Co-Kriging (via GemPy) for a single structural group (pure function).

    Parameters
    ----------
    group
        StructuralGroup-like object. Expected members:
        - `name: str`
        - `structural_elements: Sequence[... with .name]`
    grid
        RegularGrid-like object. Expected members:
        - `extent: tuple[float, float, float, float, float, float]`
        - `resolution: tuple[int, int, int]`
    group_surface_points_df
        DataFrame with columns ["X", "Y", "Z", "formation"].
    group_orientations_points_df
        DataFrame with columns ["X", "Y", "Z", "G_x", "G_y", "G_z", "formation"].

    Returns
    -------
    scalar_field : np.ndarray
        Rescaled scalar field in ZYX shape.
    scalar_values_by_element : dict[str, float]
        Rescaled scalar values mapping `element_name -> isovalue` (targets 1..n).

    Raises
    ------
    ValueError
        If required input data is missing/empty, or expected columns are absent,
        or the DataFrames include formations not in the group.
    RuntimeError
        If GemPy returns an unexpected number of scalar values at surface points.
    """
    group_elem_names = [e.name for e in group.structural_elements]
    geo_model = _build_gempy_model(
        group.name, group_elem_names, grid.extent, grid.resolution,
        group_surface_points_df, group_orientations_points_df,
    )

    # ---- compute ----
    gp.compute_model(geo_model)

    # ---- fetch results ----
    scalar_values_by_element = _scalar_values_by_element(
        group.name, group_elem_names, geo_model.solutions.raw_arrays.scalar_field_at_surface_points[0]
    )

    raw_scalar_field = geo_model.solutions.raw_arrays.scalar_field_matrix[0]
    scalar_field = np.asarray(raw_scalar_field, dtype=float).reshape(tuple(grid.resolution)).T

    # ---- rescale scalar field so that element isosurfaces map exactly to 1..n ----
    # Piecewise affine (each interval between two surfaces separately).
    try:
        rescaled_scalar_field, rescaled_scalar_values_by_element = rescale_scalar_field_safe(
            scalar_field=scalar_field,
            scalar_values_by_element=scalar_values_by_element,
        )
    except ValueError as err:
        raise ValueError(f"Group '{group.name}': {err}") from err

    return rescaled_scalar_field, rescaled_scalar_values_by_element


class GemPyFittedField:
    """
    A fitted single-series GemPy model, evaluable anywhere through GemPy's custom grid.

    GemPy keeps the solved kriging weights in its in-memory cache, so each
    evaluation only computes the kernel at the new points (about 50 µs per point
    on the CPU; GemPy's dense grid and its own meshes are switched off). Group
    fields are rescaled like :func:`interpolate_group_universal_cokriging`'s, so
    the element surfaces sit at 1..n; fault fields stay raw, like the regular
    fault interpolation.

    Attributes:
        scalar_values: Element name -> isovalue (1..n when rescaled, else GemPy's own).
    """

    def __init__(self, geo_model: Any, raw_scalar_values: Dict[str, float], rescale: bool = True) -> None:
        self._geo_model = geo_model
        self._raw_scalar_values = raw_scalar_values
        self._rescale = rescale
        if rescale:
            _, self.scalar_values = rescale_scalar_field_safe(np.zeros(0), raw_scalar_values)
        else:
            self.scalar_values = dict(raw_scalar_values)

    def evaluate(self, xyz: FloatArray) -> FloatArray:
        """Field values at points of shape ``(M, 3)``; returns shape ``(M,)``."""
        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        raw = _gempy_scalar_field_at(self._geo_model, points)
        if not self._rescale:
            return raw
        rescaled, _ = rescale_scalar_field_safe(raw, self._raw_scalar_values)
        return rescaled


class GemPyDriftFittedField(GemPyFittedField):
    """
    A single-series GemPy field fitted across faults, with fault offset terms (fault drift).

    GemPy's own co-kriging system (kernel and universal drift, exactly as GemPy builds it) is
    extended by the fault columns and solved here; GemPy evaluates the kernel part with these
    weights, and the fault terms are added before rescaling. Every evaluation runs with the
    extended solve in place, so it does not depend on GemPy's weight cache.

    The slope prior of a damped offset is given in units of the spacing between two surfaces;
    GemPy's raw field has its own units, so the prior is scaled by the raw spacing of the surfaces
    in a fit without fault terms.

    Attributes:
        scalar_values: Element name -> isovalue (1..n).
        fault_drift: The fault offset terms (in GemPy's raw units).
        fault_terms_additive: False: the field is rescaled after adding the fault terms.
    """

    fault_terms_additive = False

    def __init__(self, geo_model: Any, element_names: List[str], fault_drift: FaultDriftTerms,
                 surface_points_df: pd.DataFrame, raw_surface_spacing: float = 1.0) -> None:
        import dataclasses
        self._geo_model = geo_model
        self.fault_drift = dataclasses.replace(fault_drift, slope_prior=fault_drift.slope_prior * raw_surface_spacing)
        self._solution = None
        points = surface_points_df[["X", "Y", "Z"]].to_numpy(dtype=np.float64)
        raw = self._raw(points, None)                               # solves the extended system
        formations = surface_points_df["formation"].to_numpy()
        raw_values = {name: float(np.mean(raw[formations == name])) for name in element_names}
        super().__init__(geo_model, raw_values, rescale=True)

    @property
    def fault_coefficients(self) -> FloatArray:
        return self._solution.c_fault

    def _raw(self, points: FloatArray, fixed_sides: Optional[Sequence[float]]) -> FloatArray:
        with self._extended_solve():
            raw = _gempy_scalar_field_at(self._geo_model, points)
        return raw + self.fault_drift.columns(points, fixed_sides) @ self._solution.c_fault

    def evaluate(self, xyz: FloatArray, fixed_sides: Optional[Sequence[float]] = None) -> FloatArray:
        """Field values at points of shape ``(M, 3)``, rescaled; ``fixed_sides`` as in ``FaultDriftTerms``."""
        points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        rescaled, _ = rescale_scalar_field_safe(self._raw(points, fixed_sides), self._raw_scalar_values)
        return rescaled

    @contextlib.contextmanager
    def _extended_solve(self) -> Iterator[None]:
        """Replace GemPy's weight solve by the solve with fault columns while GemPy computes."""
        import gempy_engine.API.interp_single._interp_scalar_field as isf
        original = isf._solve_interpolation

        def solve(interp_input, kernel_options):
            if self._solution is None:
                self._solution = _solve_gempy_system_with_fault_drift(
                    self._geo_model, interp_input, kernel_options, self.fault_drift)
            sol = self._solution
            return np.r_[sol.scale * sol.w, sol.c_free]

        isf._solve_interpolation = solve
        try:
            yield
        finally:
            isf._solve_interpolation = original


def _solve_gempy_system_with_fault_drift(geo_model: Any, interp_input: Any, kernel_options: Any,
                                         fault_drift: FaultDriftTerms):
    """
    GemPy's co-kriging matrix and right-hand side, extended by the fault columns and solved.

    GemPy's system has the gradient rows (x, y, z blocks of the orientations), the surface point
    rows (each point against its surface's reference point) and the universal drift. The fault
    columns get the same functionals as GemPy's rows (see below), so the field with the fault terms
    added honours the surface points and orientations (checked in
    tests/tests_structural_modeling_components/test_fault_drift.py).
    """
    from gempy_engine.modules.kernel_constructor import kernel_constructor_interface as kc
    from gempy_engine.modules.kernel_constructor._kernels_assembler import create_cov_kernel
    from gempy_engine.modules.kernel_constructor._vectors_preparation import cov_vectors_preparation

    kernel_data = cov_vectors_preparation(interp_input, kernel_options)
    A = np.asarray(create_cov_kernel(kernel_data, kernel_options), dtype=np.float64)
    b = np.asarray(kc.yield_b_vector(interp_input.ori_internal, A.shape[0]), dtype=np.float64).reshape(-1)
    transform = geo_model.input_transform
    scale = np.asarray(transform.scale, dtype=np.float64)

    n_ori = int(interp_input.ori_internal.n_orientations)
    n_rest = int(interp_input.sp_internal.n_points)
    n_kernel = 3 * n_ori + n_rest
    dips = transform.apply_inverse(np.asarray(interp_input.ori_internal.dip_positions_tiled)[:n_ori])
    ref = transform.apply_inverse(np.asarray(interp_input.sp_internal.ref_surface_points))
    rest = transform.apply_inverse(np.asarray(interp_input.sp_internal.rest_surface_points))

    m = fault_drift.n_columns
    fault_rows = np.zeros((n_kernel, m))
    # GemPy's rows apply these functionals to the field: gradient rows (1 / gi_res) * d/dx_transformed,
    # surface point rows value(ref) - value(rest). (Its universal drift, evaluated as gi_res * x, gives
    # exactly its drift columns 1 and gi_res * (ref - rest).) The fault columns get the same functionals.
    gi_res = float(getattr(kernel_options, "gi_res", 2.0))
    for axis in range(3):
        derivative = _fault_column_derivative(fault_drift, dips, axis) / scale[axis]   # d col / d x_transformed
        fault_rows[axis * n_ori:(axis + 1) * n_ori] = derivative / gi_res
    fault_rows[3 * n_ori:] = fault_drift.columns(ref) - fault_drift.columns(rest)

    return solve_with_fault_drift(
        kernel_matrix=A[:n_kernel, :n_kernel],
        free_columns=A[:n_kernel, n_kernel:],
        values=b[:n_kernel],
        fault_columns=fault_rows,
        fault_damping=fault_drift.damping(),
    )


def _fault_column_derivative(fault_drift: FaultDriftTerms, points: FloatArray, axis: int) -> FloatArray:
    """
    Derivative of the fault columns along one axis at points, the side of each fault held constant:
    0 for the constant terms, ``F / span_axis`` for the slope term along that axis.
    """
    from core.structural_modeling_components.structural_objects.structural_objects import FaultOffsetMode
    sides = fault_drift.sides(points)
    n = sides.shape[0]
    if fault_drift.mode == FaultOffsetMode.CONSTANT:
        return np.zeros((n, fault_drift.n_columns))
    span = (np.asarray(fault_drift.extent[1::2], dtype=np.float64)
            - np.asarray(fault_drift.extent[0::2], dtype=np.float64))
    out = np.zeros((n, fault_drift.n_columns))
    for j in range(sides.shape[1]):
        out[:, 4 * j + 1 + axis] = sides[:, j] / max(span[axis], 1e-12)
    return out


def fit_group_universal_cokriging(
    *,
    group: Any,  # expected: StructuralGroup-like (group.name, group.structural_elements with .name)
    extent: Extent6,
    group_surface_points_df: pd.DataFrame,
    group_orientations_points_df: pd.DataFrame,
    fault_drift: Optional[FaultDriftTerms] = None,
) -> GemPyFittedField:
    """
    Fit the GemPy (Universal Co-Kriging) scalar field of a single structural group without evaluating it.

    Same inputs, checks and scalar values as :func:`interpolate_group_universal_cokriging`;
    with the same extent, evaluating the result at a regular grid's cell centers
    gives that function's scalar field up to float32 rounding.

    Parameters
    ----------
    group
        StructuralGroup-like object, as for :func:`interpolate_group_universal_cokriging`.
    extent
        Model extent ``(xmin, xmax, ymin, ymax, zmin, zmax)``. GemPy normalizes
        coordinates by it, so the field depends on it.
    group_surface_points_df
        DataFrame with columns ["X", "Y", "Z", "formation"].
    group_orientations_points_df
        DataFrame with columns ["X", "Y", "Z", "G_x", "G_y", "G_z", "formation"].

    Returns
    -------
    GemPyFittedField
        The fitted field and the rescaled element scalar values (1..n). With ``fault_drift``
        (interpolation across faults) a :class:`GemPyDriftFittedField`.
    """
    names = [e.name for e in group.structural_elements]
    if fault_drift is not None:
        spacing = 1.0
        if len(names) > 1:
            # units of GemPy's raw field: spacing of the surfaces in a fit without fault terms
            plain = _fit_gempy_series(group.name, names, extent, group_surface_points_df,
                                      group_orientations_points_df, rescale=True)
            raw = np.sort(np.asarray(list(plain._raw_scalar_values.values()), dtype=np.float64))
            spacing = float(np.median(np.diff(raw))) if np.all(np.diff(raw) > 0) else 1.0
        geo_model = _build_gempy_model(group.name, names, extent, (2, 2, 2),
                                       group_surface_points_df, group_orientations_points_df)
        geo_model.interpolation_options.cache_model_name = f"wbgeo_fit_{uuid.uuid4().hex}"
        return GemPyDriftFittedField(geo_model, names, fault_drift, group_surface_points_df, spacing)
    return _fit_gempy_series(
        group.name, names, extent,
        group_surface_points_df, group_orientations_points_df, rescale=True,
    )


def fit_fault_universal_cokriging(
    *,
    fault_name: str,
    extent: Extent6,
    fault_surface_points_df: pd.DataFrame,
    fault_orientations_points_df: pd.DataFrame,
) -> GemPyFittedField:
    """
    Fit the GemPy scalar field of a single fault without evaluating it.

    The fault counterpart of :func:`fit_group_universal_cokriging`, matching
    ``general_faults.interpolate_group_universal_cokriging_for_faults``: one series
    with the fault as its only surface, and the field is NOT rescaled, so
    ``scalar_values[fault_name]`` is GemPy's own isovalue of the fault surface.

    Parameters
    ----------
    fault_name
        Name of the fault; the ``formation`` of its surface points and orientations.
    extent
        Model extent ``(xmin, xmax, ymin, ymax, zmin, zmax)``. GemPy normalizes
        coordinates by it, so the field depends on it.
    fault_surface_points_df
        DataFrame with columns ["X", "Y", "Z", "formation"].
    fault_orientations_points_df
        DataFrame with columns ["X", "Y", "Z", "G_x", "G_y", "G_z", "formation"].

    Returns
    -------
    GemPyFittedField
        The raw fault field and ``{fault_name: isovalue}``.
    """
    return _fit_gempy_series(
        fault_name, [fault_name], extent,
        fault_surface_points_df, fault_orientations_points_df, rescale=False,
    )


def _fit_gempy_series(
    series_name: str,
    element_names: List[str],
    extent: Extent6,
    surface_points_df: pd.DataFrame,
    orientations_df: pd.DataFrame,
    *,
    rescale: bool,
) -> GemPyFittedField:
    """Build a single-series GemPy model over ``extent``, solve it once and wrap it for evaluation."""
    geo_model = _build_gempy_model(
        series_name, element_names, extent, (2, 2, 2), surface_points_df, orientations_df
    )
    # GemPy caches solved weights under "<cache_model_name>.<stack>" and checks a hash of
    # the input's repr (which numpy truncates for large arrays). A name of its own keeps
    # this field's weights from being replaced, or mistaken, by another series'.
    geo_model.interpolation_options.cache_model_name = f"wbgeo_fit_{uuid.uuid4().hex}"
    # The first evaluation solves (and caches) the weights and gives the values at the surface points.
    _gempy_scalar_field_at(geo_model, surface_points_df[["X", "Y", "Z"]].to_numpy(dtype=np.float64))
    raw_at_sp = geo_model.solutions.octrees_output[0].outputs_centers[0].scalar_field_at_sp
    raw_scalar_values = _scalar_values_by_element(series_name, element_names, raw_at_sp)
    try:
        return GemPyFittedField(geo_model, raw_scalar_values, rescale=rescale)
    except ValueError as err:
        raise ValueError(f"Group '{series_name}': {err}") from err


def _gempy_scalar_field_at(geo_model: Any, points: FloatArray) -> FloatArray:
    """Raw GemPy scalar field at points, computed on the custom grid alone."""
    gp.set_custom_grid(geo_model.grid, points)
    geo_model.grid.active_grids = gp.data.Grid.GridTypes.CUSTOM
    gp.compute_model(geo_model)
    output = geo_model.solutions.octrees_output[0].outputs_centers[0]
    # GemPy puts its own root octree cells in front of the custom grid; slice ours out.
    return np.asarray(output.exported_fields.scalar_field[output.grid.custom_grid_slice], dtype=np.float64)


def _build_gempy_model(
    series_name: str,
    element_names: List[str],
    extent: Sequence[float],
    resolution: Sequence[int],
    group_surface_points_df: pd.DataFrame,
    group_orientations_points_df: pd.DataFrame,
) -> Any:
    """Check the inputs and build the single-series GemPy model (shared by all entry points)."""
    # ---- validation ----
    if group_surface_points_df is None or group_surface_points_df.empty:
        raise ValueError(f"No surface points provided for group '{series_name}'")
    if group_orientations_points_df is None or group_orientations_points_df.empty:
        raise ValueError(f"No orientations provided for group '{series_name}'")

    for col in ("X", "Y", "Z", "formation"):
        if col not in group_surface_points_df.columns:
            raise ValueError(f"Surface points for '{series_name}' missing column '{col}'")
    for col in ("X", "Y", "Z", "G_x", "G_y", "G_z", "formation"):
        if col not in group_orientations_points_df.columns:
            raise ValueError(f"Orientations for '{series_name}' missing column '{col}'")

    # Ensure the formations in the DFs belong to this group
    group_elem_names = list(element_names)
    unknown_sp = set(group_surface_points_df["formation"].unique()) - set(group_elem_names)
    if unknown_sp:
        raise ValueError(
            f"Surface points for group '{series_name}' contain formations not in the group: {sorted(unknown_sp)}"
        )
    unknown_ori = set(group_orientations_points_df["formation"].unique()) - set(group_elem_names)
    if unknown_ori:
        raise ValueError(
            f"Orientations for group '{series_name}' contain formations not in the group: {sorted(unknown_ori)}"
        )

    # ---- build GemPy data tables ----
    surface_data = gp.data.surface_points.SurfacePointsTable.from_arrays(
        x=group_surface_points_df["X"].to_numpy(),
        y=group_surface_points_df["Y"].to_numpy(),
        z=group_surface_points_df["Z"].to_numpy(),
        names=group_surface_points_df["formation"].to_numpy(),
        nugget=np.zeros(len(group_surface_points_df)),
        name_id_map=None,
    )

    # GemPy treats G_x/G_y/G_z as gradient values, so differing lengths would weight the points differently
    unit_gradients = normalize_vectors(group_orientations_points_df[["G_x", "G_y", "G_z"]].to_numpy(dtype=float))

    orientation_data = gp.data.orientations.OrientationsTable.from_arrays(
        x=group_orientations_points_df["X"].to_numpy(),
        y=group_orientations_points_df["Y"].to_numpy(),
        z=group_orientations_points_df["Z"].to_numpy(),
        G_x=unit_gradients[:, 0],
        G_y=unit_gradients[:, 1],
        G_z=unit_gradients[:, 2],
        names=group_orientations_points_df["formation"].to_numpy(),
        nugget=np.zeros(len(group_orientations_points_df)),
        name_id_map=surface_data.name_id_map,
    )

    gp_structural_frame = gp.data.structural_frame.StructuralFrame.from_data_tables(
        surface_data, orientation_data
    )

    # ---- create model ----
    # NOTE: GemPy typing expects list/ndarray; convert tuples at call site only.
    geo_model = gp.create_geomodel(
        project_name="uk_group",
        extent=list(extent),
        resolution=list(resolution),
        structural_frame=gp_structural_frame,
    )
    # GemPy's own surface meshes are never used here and dominate the compute time.
    geo_model.interpolation_options.evaluation_options.mesh_extraction = False

    # Map one series (group) to its surfaces (elements)
    series_to_surfaces: Dict[str, list[str]] = {series_name: group_elem_names}
    gp.map_stack_to_surfaces(gempy_model=geo_model, mapping_object=series_to_surfaces)

    return geo_model


def _scalar_values_by_element(series_name: str, group_elem_names: List[str], raw_scalar_vals: Any) -> Dict[str, float]:
    """Element name -> GemPy's scalar value at its surface points (before rescaling)."""
    if len(raw_scalar_vals) != len(group_elem_names):
        raise RuntimeError(
            f"GemPy returned {len(raw_scalar_vals)} scalar values but group '{series_name}' has "
            f"{len(group_elem_names)} elements."
        )
    return {name: float(val) for name, val in zip(group_elem_names, raw_scalar_vals)}


def _longest_ordered_run(values: np.ndarray) -> List[int]:
    """Indices of the longest strictly decreasing subsequence of `values` (the earliest one on ties)."""
    n = len(values)
    best_len = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if values[j] > values[i] and best_len[j] + 1 > best_len[i]:
                best_len[i], prev[i] = best_len[j] + 1, j
    if n == 0:
        return []
    i = max(range(n), key=lambda k: (best_len[k], -k))
    run = []
    while i != -1:
        run.append(i)
        i = prev[i]
    return run[::-1]


def rescale_scalar_field_safe(
    scalar_field: np.ndarray,
    scalar_values_by_element: Dict[str, float],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Rescale a scalar field so that element isosurfaces map to 1..n.

    This uses a piecewise affine transform so that:
      - for n == 1: a pure shift makes the only surface map to 1
      - for n >= 2: each interval between consecutive surfaces is rescaled independently

    Parameters
    ----------
    scalar_field
        Scalar field array (any shape).
    scalar_values_by_element
        Mapping element_name -> scalar value extracted at the corresponding surface points, in the
        stratigraphic order of the group (youngest -> oldest).

    Returns
    -------
    S_new
        Rescaled scalar field (sign flipped first if GemPy's field increases towards the older formations).
    scalar_values_rescaled
        Target scalar values by element: oldest = 1 ... youngest = n.

    Raises
    ------
    ValueError
        If GemPy's values do not follow the stratigraphic order in either direction; names the
        formations out of order.
    """
    # The labels follow the stratigraphic order of the group (the dict is in group order, youngest -> oldest),
    # not the order of GemPy's values: sorting by value would silently relabel the formations when GemPy's
    # field puts one out of order, and the youngest-first lithology fill would then drop formations.
    names = list(scalar_values_by_element)
    raw = np.array([scalar_values_by_element[name] for name in names], dtype=float)
    # Keep the longest run of units that is in stratigraphic order, in either direction of the field
    # (a single outlier must neither flip the field nor be blamed on its neighbours). Ties keep GemPy's
    # direction (younger = higher, as with the other methods).
    keep_down = _longest_ordered_run(raw)
    keep_up = _longest_ordered_run(-raw)
    if len(keep_up) > len(keep_down):
        raw = -raw
        scalar_field = -scalar_field
        keep_down = keep_up
    out_of_order = [names[i] for i in range(len(names)) if i not in keep_down]
    if out_of_order:
        values = ", ".join(f"{name} {value:.4f}" for name, value in zip(names, raw))
        raise ValueError(
            f"Universal Co-Kriging: the fitted field puts {', '.join(repr(n) for n in out_of_order)} out of "
            f"the stratigraphic order of the group (field values at the surface points, youngest to oldest: "
            f"{values}; they should decrease). The surfaces would cross, and a formation would vanish "
            "from the model. Check the data of these formations (too few points, or points that contradict "
            "the order), or use another interpolation method.")
    items = list(zip(names, raw))[::-1]   # oldest first -> labels 1..n

    old_vals = np.array([v for _, v in items], dtype=float)
    n = len(old_vals)

    if n == 0:
        raise ValueError("No elements to rescale")

    # ------------------
    # n = 1 → pure shift
    # ------------------
    if n == 1:
        s0 = old_vals[0]
        shift = 1.0 - s0
        S_new = scalar_field + shift

        scalar_values_rescaled: Dict[str, float] = {
            items[0][0]: 1.0
        }

        return S_new, scalar_values_rescaled

    # ------------------
    # n >= 2 → piecewise affine
    # ------------------
    new_vals = np.arange(1, n + 1, dtype=float)

    slopes = np.diff(new_vals) / np.diff(old_vals)
    slope_lo = slopes[0]
    slope_hi = slopes[-1]

    S = scalar_field
    S_new = np.empty_like(S, dtype=float)

    # Below first surface
    mask = S <= old_vals[0]
    S_new[mask] = new_vals[0] + slope_lo * (S[mask] - old_vals[0])

    # Between surfaces
    for i in range(n - 1):
        lo, hi = old_vals[i], old_vals[i + 1]
        mask = (S > lo) & (S <= hi)
        S_new[mask] = new_vals[i] + slopes[i] * (S[mask] - lo)

    # Above last surface
    mask = S > old_vals[-1]
    S_new[mask] = new_vals[-1] + slope_hi * (S[mask] - old_vals[-1])

    scalar_values_rescaled: Dict[str, float] = {
        name: float(val)
        for name, val in zip([k for k, _ in items], new_vals)
    }

    return S_new, scalar_values_rescaled
