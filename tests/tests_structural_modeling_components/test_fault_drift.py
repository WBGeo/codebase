"""
Fault drift: interpolating a group across its faults with fault offset terms (FaultOffsetMode).

Synthetic model in metres: one planar normal fault dipping 60 deg towards +x through the model
centre, three gently folded surfaces (s1 oldest .. s3 youngest, 150 m apart) and a hanging wall that
is lower by a throw that is constant or varies along strike. Asymmetric grid (25 x 20 x 15) to
catch axis-order bugs. The expected lithology is analytic.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import RBFInterpolator

import core.structural_modeling_components.general as general
import core.structural_modeling_components.general_faults as gf
from core.object_components import InputData_FaultElements, InputData_StructuralElements, StructuralModelResults
from core.structural_modeling_components.interpolator_functions.fault_drift import (
    FaultDriftTerms,
    FaultSideField,
    solve_with_fault_drift,
)
from core.structural_modeling_components.interpolator_functions.fitted_field import KrigingFittedField
from core.structural_modeling_components.interpolator_functions.radial_basis_function import DriftRBFFittedField
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid, RegularGrid
from core.structural_modeling_components.structural_objects.structural_objects import (
    FaultOffsetMode,
    InterpolationMethod,
)

EXTENT = (0.0, 1000.0, 0.0, 800.0, 0.0, 600.0)
RES = (25, 20, 15)
CENTRE = np.array([500.0, 400.0, 300.0])
DIP = np.radians(60.0)
NORMAL = np.array([np.sin(DIP), 0.0, np.cos(DIP)])
BASES = {"s1": 150.0, "s2": 300.0, "s3": 450.0}          # oldest -> youngest
DRIFT_METHODS = [InterpolationMethod.UNIVERSAL_KRIGING, InterpolationMethod.ORDINARY_KRIGING,
                 InterpolationMethod.RADIAL_BASIS_FUNCTION]
DRIFT_MODES = [FaultOffsetMode.CONSTANT, FaultOffsetMode.DAMPED_LINEAR]


def constant_throw(y):
    return np.full_like(np.asarray(y, dtype=float), 120.0)


def varying_throw(y):
    return 50.0 + 150.0 * np.asarray(y, dtype=float) / 800.0


def hanging_wall(xyz) -> np.ndarray:
    return (np.asarray(xyz, dtype=float).reshape(-1, 3) - CENTRE) @ NORMAL > 0


def surface_z(name, x, y, hanging, throw=constant_throw):
    z = BASES[name] + 0.06 * (y - 400.0) + 30.0 * np.sin(x / 250.0)
    return np.where(hanging, z - throw(y), z)


def true_normals(x: np.ndarray) -> np.ndarray:
    """Unit normals of the folded surfaces at x (the throw does not change them)."""
    g = np.c_[-(30.0 / 250.0) * np.cos(np.asarray(x, dtype=float) / 250.0), np.full(len(x), -0.06), np.ones(len(x))]
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def make_inputs(hw_plan: dict, throw=constant_throw, seed: int = 0, fw_per_surface: int = 10,
                young_group: bool = False, normals: bool = False, hw_normals: bool = False):
    """Structural and fault input data. ``hw_plan``: surface -> number of hanging-wall points.

    Orientations: by default two per formation with one fixed tilt (methods that ignore
    orientations); ``normals`` puts the true surface normals at three footwall points per
    formation (for UCK), ``hw_normals`` also at two hanging-wall points per formation.
    """
    rng = np.random.default_rng(seed)
    rows = []

    def sample(name, n, hanging):
        out = 0
        while out < n:
            x, y = rng.uniform(30, 970), rng.uniform(30, 770)
            z = float(surface_z(name, x, y, hanging, throw))
            if 15 < z < 585 and bool(hanging_wall([x, y, z])[0]) == hanging:
                rows.append({"X": x, "Y": y, "Z": z, "formation": name})
                out += 1

    for name in BASES:
        sample(name, fw_per_surface, False)
    for name, n in hw_plan.items():
        sample(name, n, True)
    mapping = {"Old": ("s3", "s2", "s1")}
    if young_group:
        # a younger, unfaulted group above an unconformity at ~500 m, continuous across the fault
        for name, z0 in (("u2", 560.0), ("u1", 500.0)):
            for x, y in rng.uniform([30, 30], [970, 770], size=(12, 2)):
                rows.append({"X": x, "Y": y, "Z": z0 + 0.03 * (x - 500.0), "formation": name})
        mapping = {"Young": ("u2", "u1"), **mapping}
        # the old group only below the unconformity
        rows = [r for r in rows if r["formation"].startswith("u") or r["Z"] < 500.0 + 0.03 * (r["X"] - 500.0)]
    sp = pd.DataFrame(rows)
    if normals:
        hw = hanging_wall(sp[["X", "Y", "Z"]].to_numpy())
        pick = sp[~hw].groupby("formation").head(3)
        if hw_normals:
            pick = pd.concat([pick, sp[hw].groupby("formation").head(2)])
        g = true_normals(pick["X"].to_numpy())
        ori = pick[["X", "Y", "Z", "formation"]].assign(G_x=g[:, 0], G_y=g[:, 1], G_z=g[:, 2])
    else:
        ori = sp.groupby("formation").head(2)[["X", "Y", "Z", "formation"]].assign(G_x=0.0, G_y=-0.06, G_z=1.0)
    elements = InputData_StructuralElements(name="drift_test", mapping_object=mapping, surface_points=sp,
                                            orientations=ori)

    fy, fz = np.meshgrid(np.linspace(50, 750, 5), np.linspace(50, 550, 5))
    fx = CENTRE[0] - (fz - CENTRE[2]) * NORMAL[2] / NORMAL[0]
    f_sp = pd.DataFrame({"X": fx.ravel(), "Y": fy.ravel(), "Z": fz.ravel(), "formation": "F1"})
    f_ori = pd.DataFrame({"X": [500.0], "Y": [400.0], "Z": [300.0], "G_x": [NORMAL[0]], "G_y": [0.0],
                          "G_z": [NORMAL[2]], "formation": ["F1"]})
    faults = InputData_FaultElements(name="drift_faults", fault_names=["F1"], fault_surface_points=f_sp,
                                     fault_orientations=f_ori)
    return elements, faults


def expected_units(grid: RegularGrid, throw=constant_throw, young_group: bool = False) -> np.ndarray:
    return expected_units_at(grid.grid_coordinates, throw, young_group).reshape(tuple(grid.resolution))


def expected_units_at(pts: np.ndarray, throw=constant_throw, young_group: bool = False) -> np.ndarray:
    hw = hanging_wall(pts)
    units = np.zeros(len(pts), dtype=int)
    for name in BASES:
        units += (pts[:, 2] >= surface_z(name, pts[:, 0], pts[:, 1], hw, throw)).astype(int)
    if young_group:
        u1 = 500.0 + 0.03 * (pts[:, 0] - 500.0)
        u2 = 560.0 + 0.03 * (pts[:, 0] - 500.0)
        units = np.where(pts[:, 2] >= u1, 4 + (pts[:, 2] >= u2), units)
    return units


@pytest.fixture(scope="module")
def grid() -> RegularGrid:
    return RegularGrid(extent=EXTENT, resolution=RES)


_FAULT_MODEL_CACHE: dict = {}


def fault_model(grid, faults):
    key = id(grid)
    if key not in _FAULT_MODEL_CACHE:          # one fault geometry for all tests
        _FAULT_MODEL_CACHE[key] = gf.compute_fault_domains(gf.build_fault_frame(faults, grid))
    return _FAULT_MODEL_CACHE[key]


def run(grid, elements, faults, method, mode, extract_meshes=False, activity=None):
    frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                           fault_model_results=fault_model(grid, faults))
    for g in frame.structural_groups:
        g.set_interpolation_method(method)
    if activity:
        for fault, group in activity.items():
            frame.set_fault_activity_by_group(fault_name=fault, group_name=group)
    frame.fault_offset_mode = mode
    return general.compute_structural_model(frame, extract_meshes=extract_meshes).structural_frame


def accuracy(frame, grid, throw=constant_throw, young_group=False, side=None) -> float:
    expected = expected_units(grid, throw, young_group)
    hw = hanging_wall(grid.grid_coordinates).reshape(tuple(grid.resolution))
    sel = np.ones_like(hw) if side is None else (hw if side == "HW" else ~hw)
    return float((frame.lith_block == expected)[sel].mean())


# --- unit tests of the fault terms and the solver ---------------------------------------------------

def _plane_side(name="F"):
    """Fault field = signed distance to the plane x = 500 on a small grid."""
    xs, ys, zs = np.arange(0, 1001, 100.0), np.arange(0, 801, 100.0), np.arange(0, 601, 100.0)
    X = np.broadcast_to(xs[:, None, None], (len(xs), len(ys), len(zs)))
    return FaultSideField(name=name, field=np.array(X - 500.0), isovalue=0.0, origin=(0.0, 0.0, 0.0),
                          spacing=(100.0, 100.0, 100.0))


def test_fault_columns_and_damping():
    pts = np.array([[200.0, 400.0, 300.0], [800.0, 400.0, 300.0], [800.0, 0.0, 600.0]])
    const = FaultDriftTerms(faults=[_plane_side()], mode=FaultOffsetMode.CONSTANT, extent=EXTENT)
    np.testing.assert_array_equal(const.columns(pts)[:, 0], [0.0, 1.0, 1.0])
    np.testing.assert_array_equal(const.damping(), [0.0])

    damped = FaultDriftTerms(faults=[_plane_side()], mode=FaultOffsetMode.DAMPED_LINEAR, extent=EXTENT,
                             slope_prior=0.5)
    cols = damped.columns(pts)
    assert cols.shape == (3, 4)
    np.testing.assert_allclose(cols[2], [1.0, 0.3, -0.5, 0.5])      # F, F x', F y', F z' (x' in -0.5..0.5)
    np.testing.assert_array_equal(damped.damping(), [0.0, -4.0, -4.0, -4.0])
    # fixed sides replace the side function
    np.testing.assert_array_equal(damped.columns(pts, fixed_sides=[0.0]), np.zeros((3, 4)))
    np.testing.assert_allclose(damped.offsets([1.0, 0.0, 2.0, 0.0], pts)[:, 0], [1.0, 1.0, 0.0])  # 1 + 2 y'


def test_offsets_the_data_cannot_determine_are_dropped():
    """A fault with all points on one side, or one that splits the points exactly like another fault,
    has an undetermined offset (its column equals the constant term or the other fault's column)."""
    from core.structural_modeling_components.interpolator_functions.fault_drift import estimable_fault_indices
    both = np.array([[200.0, 400.0, 300.0], [300.0, 100.0, 200.0], [800.0, 400.0, 300.0], [700.0, 600.0, 100.0]])
    one_side = both[:2]
    terms = FaultDriftTerms(faults=[_plane_side("A")], mode=FaultOffsetMode.CONSTANT, extent=EXTENT)
    assert estimable_fault_indices(terms, both) == [0]
    assert estimable_fault_indices(terms, one_side) == []
    twins = FaultDriftTerms(faults=[_plane_side("A"), _plane_side("B")], mode=FaultOffsetMode.DAMPED_LINEAR,
                            extent=EXTENT)
    assert estimable_fault_indices(twins, both) == [0]

def test_separate_domains_is_not_a_drift_mode():
    with pytest.raises(ValueError, match="CONSTANT or DAMPED_LINEAR"):
        FaultDriftTerms(faults=[], mode=FaultOffsetMode.SEPARATE_DOMAINS, extent=EXTENT)


@pytest.mark.parametrize("kernel", ["thin_plate_spline", "cubic", "quintic", "linear", "gaussian"])
def test_drift_rbf_without_faults_equals_scipy(kernel):
    rng = np.random.default_rng(1)
    p, v, q = rng.uniform(0, 1000, (40, 3)), rng.uniform(1, 3, 40), rng.uniform(0, 1000, (300, 3))
    eps = 0.004 if kernel == "gaussian" else 1.0
    params = SimpleNamespace(kernel=kernel, epsilon=eps, smoothing=0.05, neighbors=None)
    empty = FaultDriftTerms(faults=[], mode=FaultOffsetMode.CONSTANT, extent=EXTENT)
    ours = DriftRBFFittedField(p, v, {}, np.ones(3), params, empty).evaluate(q)
    scipy_rbf = RBFInterpolator(p, v, kernel=kernel, smoothing=0.05, epsilon=eps if kernel == "gaussian" else None)
    np.testing.assert_allclose(ours, scipy_rbf(q), atol=1e-8)


def test_kriging_with_an_empty_fault_drift_is_unchanged():
    from pykrige.uk3d import UniversalKriging3D
    rng = np.random.default_rng(2)
    p, v, q = rng.uniform(0, 1000, (30, 3)), rng.uniform(1, 3, 30), rng.uniform(0, 1000, (200, 3))
    uk = UniversalKriging3D(p[:, 0], p[:, 1], p[:, 2], v, variogram_model="gaussian",
                            variogram_parameters=[1.0, 800.0, 1e-6], drift_terms=["regional_linear"])
    empty = FaultDriftTerms(faults=[], mode=FaultOffsetMode.DAMPED_LINEAR, extent=EXTENT)
    np.testing.assert_allclose(KrigingFittedField(uk, {}, fault_drift=empty).evaluate(q),
                               KrigingFittedField(uk, {}).evaluate(q), atol=1e-8)


def test_solver_recovers_a_known_offset():
    """A field that is linear plus a step of 0.8 at x=500: the fault coefficient is 0.8."""
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1000, (60, 3))
    terms = FaultDriftTerms(faults=[_plane_side()], mode=FaultOffsetMode.CONSTANT, extent=EXTENT)
    v = 1.0 + p[:, 2] / 150.0 + 0.8 * terms.columns(p)[:, 0]
    from scipy.spatial.distance import cdist
    K = -cdist(p, p)                                   # linear kernel
    sol = solve_with_fault_drift(K, np.c_[np.ones(60), p], v, terms.columns(p), terms.damping())
    assert sol.c_fault[0] == pytest.approx(0.8, abs=1e-6)


def test_throw_is_the_vertical_separation_where_the_horizons_meet_the_fault():
    """Layers dipping 45 deg, horizons 150 m apart vertically, offset 0.8 at the fault x = 500: the throw
    is 0.8 * 150 = 120 m (the separation perpendicular to the layers would be 85 m). Points on the
    fault far above the group's horizons, where the field would be extrapolated (here: made flat),
    are not measured."""
    from core.structural_modeling_components.interpolator_functions.fault_drift import summarize_offsets
    terms = FaultDriftTerms(faults=[_plane_side()], mode=FaultOffsetMode.CONSTANT, extent=EXTENT)

    def field(xyz, sides):
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        layers = (xyz[:, 2] + xyz[:, 0] - 500.0) / 150.0          # isovalues 1..3 at z = 650..950 at the fault
        layers = np.where(xyz[:, 2] > 1300.0, 9.0, layers)        # "eroded" far above: flat
        return layers + 0.8 * terms.columns(xyz, sides)[:, 0]

    zs = np.linspace(0.0, 1500.0, 61)
    on_fault = np.c_[np.full_like(zs, 500.0), np.full_like(zs, 400.0), zs]
    s = summarize_offsets(terms, {"F": on_fault}, field, spacing=(10.0, 10.0, 10.0), isovalues=[1.0, 2.0, 3.0])["F"]
    assert s["offset_value"] == pytest.approx(0.8)
    assert s["throw_min"] == pytest.approx(120.0, rel=1e-6)
    assert s["throw_max"] == pytest.approx(120.0, rel=1e-6)


# --- pipeline -------------------------------------------------------------------------------------

def test_strict_domains_refuse_a_hanging_wall_with_too_few_points(grid):
    elements, faults = make_inputs({"s2": 2})
    with pytest.raises(ValueError, match="Input data validation failed"):
        run(grid, elements, faults, InterpolationMethod.UNIVERSAL_KRIGING, FaultOffsetMode.SEPARATE_DOMAINS)


@pytest.mark.parametrize("mode", DRIFT_MODES, ids=lambda m: m.value)
@pytest.mark.parametrize("method", DRIFT_METHODS, ids=lambda m: m.name)
def test_drift_models_a_data_poor_hanging_wall(grid, method, mode):
    """Two hanging-wall points: strict domains refuse the model; the drift takes the footwall trend."""
    elements, faults = make_inputs({"s2": 2})
    frame = run(grid, elements, faults, method, mode)
    assert accuracy(frame, grid, side="FW") >= 0.95
    assert accuracy(frame, grid, side="HW") >= 0.88          # strict domains with plenty of data: ~100 %
    offsets = frame["Old"].fault_offsets
    assert set(offsets) == {"F1"}
    assert offsets["F1"]["throw_median"] == pytest.approx(120.0, rel=0.4)
    assert frame.fault_offset_mode == mode


@pytest.mark.parametrize("method", [InterpolationMethod.UNIVERSAL_KRIGING, InterpolationMethod.RADIAL_BASIS_FUNCTION],
                         ids=lambda m: m.name)
def test_damped_offset_follows_a_varying_throw_better_than_a_constant_one(grid, method):
    """Throw 50 -> 200 m along strike, 12 hanging-wall points (strict domains with plenty of data: ~100 %)."""
    elements, faults = make_inputs({"s2": 6, "s3": 6}, throw=varying_throw, seed=4)
    const = run(grid, elements, faults, method, FaultOffsetMode.CONSTANT)
    damped = run(grid, elements, faults, method, FaultOffsetMode.DAMPED_LINEAR)
    acc_const = accuracy(const, grid, varying_throw, side="HW")
    acc_damped = accuracy(damped, grid, varying_throw, side="HW")
    assert acc_damped >= 0.93
    assert acc_damped > acc_const
    t_damped = damped["Old"].fault_offsets["F1"]
    t_const = const["Old"].fault_offsets["F1"]
    assert t_damped["throw_max"] - t_damped["throw_min"] > 30.0          # true: 150 m change, damped
    assert t_const["throw_max"] - t_const["throw_min"] < t_damped["throw_max"] - t_damped["throw_min"]


@pytest.mark.parametrize("method", [InterpolationMethod.UNIVERSAL_KRIGING, InterpolationMethod.RADIAL_BASIS_FUNCTION],
                         ids=lambda m: m.name)
def test_damped_offset_stays_nearly_constant_with_few_points(grid, method):
    """Constant 120 m throw, 4 hanging-wall points: the damped offset must not run away (an undamped one
    would). The accuracy is limited by the fold far from the fault, where the hanging wall has no data."""
    elements, faults = make_inputs({"s2": 4}, throw=constant_throw, seed=5)
    damped = run(grid, elements, faults, method, FaultOffsetMode.DAMPED_LINEAR)
    assert accuracy(damped, grid, side="HW") >= 0.93
    t = damped["Old"].fault_offsets["F1"]
    assert 90.0 < t["throw_min"] and t["throw_max"] < 150.0


def test_a_fault_that_stops_below_a_group_adds_no_offset_to_it(grid):
    """Fault activity: the young group is not cut by F1, so it is interpolated as in strict mode."""
    elements, faults = make_inputs({"s2": 3}, young_group=True, seed=6)
    activity = {"F1": "Old"}
    drift = run(grid, elements, faults, InterpolationMethod.UNIVERSAL_KRIGING, FaultOffsetMode.CONSTANT,
                activity=activity)
    assert drift["Young"].fault_offsets is None
    assert set(drift["Old"].fault_offsets) == {"F1"}
    assert accuracy(drift, grid, young_group=True) >= 0.95
    # the young group's field is the same as with strict domains (rich enough there to run strict)
    elements_rich, _ = make_inputs({"s1": 8, "s2": 8, "s3": 8}, young_group=True, seed=6)
    strict = run(grid, elements_rich, faults, InterpolationMethod.UNIVERSAL_KRIGING,
                 FaultOffsetMode.SEPARATE_DOMAINS, activity=activity)
    drift_rich = run(grid, elements_rich, faults, InterpolationMethod.UNIVERSAL_KRIGING,
                     FaultOffsetMode.CONSTANT, activity=activity)
    np.testing.assert_allclose(drift_rich["Young"].scalar_field, strict["Young"].scalar_field, atol=1e-9)


def _run_geoinr(grid, elements, faults, mode, seed=2):
    frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                           fault_model_results=fault_model(grid, faults))
    frame["Old"].set_interpolation_method(InterpolationMethod.GEOINR)
    frame["Old"].configure_interpolation_params(epochs=1000, seed=seed)
    frame.fault_offset_mode = mode
    return general.compute_structural_model(frame, extract_meshes=False).structural_frame


@pytest.mark.parametrize("mode", DRIFT_MODES, ids=lambda m: m.value)
def test_geoinr_models_a_data_poor_hanging_wall(grid, mode):
    """GeoINR trains the fault offsets together with the network (seeded)."""
    elements, faults = make_inputs({"s2": 2})
    frame = _run_geoinr(grid, elements, faults, mode)
    assert accuracy(frame, grid, side="FW") >= 0.95
    assert accuracy(frame, grid, side="HW") >= 0.90
    throw = frame["Old"].fault_offsets["F1"]
    assert throw["throw_median"] == pytest.approx(120.0, rel=0.3)
    assert throw["throw_max"] - throw["throw_min"] < 60.0          # stays close to constant


def test_geoinr_damped_offset_follows_a_varying_throw(grid):
    elements, faults = make_inputs({"s2": 6, "s3": 6}, throw=varying_throw, seed=4)
    const = _run_geoinr(grid, elements, faults, FaultOffsetMode.CONSTANT)
    damped = _run_geoinr(grid, elements, faults, FaultOffsetMode.DAMPED_LINEAR)
    assert accuracy(damped, grid, varying_throw, side="HW") > accuracy(const, grid, varying_throw, side="HW") + 0.02
    t = damped["Old"].fault_offsets["F1"]
    assert t["throw_max"] - t["throw_min"] > 60.0                  # true: 50 -> 200 m


# --- Universal Co-Kriging (GemPy's system with fault columns) ---------------------------------------

def _uck_fit(grid, elements, faults, mode):
    from core.structural_modeling_components.interpolator_functions.universal_cokriging import (
        fit_group_universal_cokriging)
    frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                           fault_model_results=fault_model(grid, faults))
    frame.fault_offset_mode = mode
    terms = (general.build_fault_drift_terms(frame, list(frame.fault_frame.fault_elements))
             if mode != FaultOffsetMode.SEPARATE_DOMAINS else None)
    return fit_group_universal_cokriging(group=frame["Old"], extent=EXTENT,
                                         group_surface_points_df=elements.surface_points,
                                         group_orientations_points_df=elements.orientations, fault_drift=terms)


def test_uck_with_an_empty_fault_drift_equals_gempy(grid):
    from core.structural_modeling_components.interpolator_functions.universal_cokriging import (
        fit_group_universal_cokriging)
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8}, normals=True, hw_normals=True)
    group = general.build_structural_frame(input_data_elements=elements, grid=grid)["Old"]
    args = dict(group=group, extent=EXTENT, group_surface_points_df=elements.surface_points,
                group_orientations_points_df=elements.orientations)
    plain = fit_group_universal_cokriging(**args)
    empty = fit_group_universal_cokriging(**args, fault_drift=FaultDriftTerms(
        faults=[], mode=FaultOffsetMode.DAMPED_LINEAR, extent=EXTENT))
    q = np.random.default_rng(0).uniform(EXTENT[::2], EXTENT[1::2], (300, 3))
    np.testing.assert_allclose(empty.evaluate(q), plain.evaluate(q), atol=1e-9)
    assert empty.scalar_values == plain.scalar_values


@pytest.mark.parametrize("mode", DRIFT_MODES, ids=lambda m: m.value)
def test_uck_with_a_fault_drift_honours_points_and_orientations(grid, mode):
    """The fault columns use GemPy's own row conventions: the field with the fault terms is exact."""
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8}, normals=True, hw_normals=True)
    fitted = _uck_fit(grid, elements, faults, mode)
    sp = elements.surface_points
    values = fitted.evaluate(sp[["X", "Y", "Z"]].to_numpy())
    for name in BASES:
        np.testing.assert_allclose(values[sp["formation"].to_numpy() == name], fitted.scalar_values[name], atol=1e-6)
    ori = elements.orientations
    points = ori[["X", "Y", "Z"]].to_numpy()
    grad = np.column_stack([(fitted.evaluate(points + e) - fitted.evaluate(points - e)) / 2.0 for e in np.eye(3)])
    direction = grad / np.linalg.norm(grad, axis=1, keepdims=True)
    np.testing.assert_allclose(direction, ori[["G_x", "G_y", "G_z"]].to_numpy(), atol=1e-3)


@pytest.mark.parametrize("mode", DRIFT_MODES, ids=lambda m: m.value)
def test_uck_models_a_data_poor_hanging_wall(grid, mode):
    """Two hanging-wall points and no hanging-wall orientations: strict UCK refuses this model."""
    elements, faults = make_inputs({"s2": 2}, normals=True)
    with pytest.raises(ValueError, match="orientation"):
        run(grid, elements, faults, InterpolationMethod.UNIVERSAL_COKRIGING, FaultOffsetMode.SEPARATE_DOMAINS)
    frame = run(grid, elements, faults, InterpolationMethod.UNIVERSAL_COKRIGING, mode)
    assert accuracy(frame, grid, side="FW") >= 0.98
    assert accuracy(frame, grid, side="HW") >= 0.95
    throw = frame["Old"].fault_offsets["F1"]
    assert throw["throw_median"] == pytest.approx(120.0, rel=0.15)
    assert throw["throw_max"] - throw["throw_min"] < 30.0


def test_uck_offsets_beat_strict_domains_with_rich_data(grid):
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8}, normals=True, hw_normals=True)
    strict = run(grid, elements, faults, InterpolationMethod.UNIVERSAL_COKRIGING, FaultOffsetMode.SEPARATE_DOMAINS)
    const = run(grid, elements, faults, InterpolationMethod.UNIVERSAL_COKRIGING, FaultOffsetMode.CONSTANT)
    assert accuracy(const, grid) >= accuracy(strict, grid)
    assert const["Old"].fault_offsets["F1"]["offset_value"] == pytest.approx(0.8, abs=0.05)   # 120 m / 150 m


def test_uck_damped_offset_follows_a_varying_throw(grid):
    elements, faults = make_inputs({"s2": 6, "s3": 6}, throw=varying_throw, seed=4, normals=True)
    const = run(grid, elements, faults, InterpolationMethod.UNIVERSAL_COKRIGING, FaultOffsetMode.CONSTANT)
    damped = run(grid, elements, faults, InterpolationMethod.UNIVERSAL_COKRIGING, FaultOffsetMode.DAMPED_LINEAR)
    assert accuracy(damped, grid, varying_throw, side="HW") > accuracy(const, grid, varying_throw, side="HW") + 0.02
    t = damped["Old"].fault_offsets["F1"]
    assert t["throw_max"] - t["throw_min"] > 60.0


# --- LoopStructural: Finite Differences (FDI) and Piecewise Linear (PLI) ------------------------

FDI = InterpolationMethod.FINITE_DIFFERENCES
PLI = InterpolationMethod.PIECEWISE_LINEAR
LOOP_METHODS = pytest.mark.parametrize("method", [FDI, PLI], ids=lambda m: m.name)


@LOOP_METHODS
def test_loopstructural_with_an_empty_fault_drift_equals_loopstructural(method):
    """No fault columns: our solve of LoopStructural's system gives LoopStructural's own field."""
    from core.structural_modeling_components.interpolator_functions.finite_difference import (
        fit_group_finite_differences,
    )
    from core.structural_modeling_components.interpolator_functions.piecewise_linear import (
        fit_group_piecewise_linear,
    )
    fit = fit_group_finite_differences if method == FDI else fit_group_piecewise_linear
    elements, _ = make_inputs({"s1": 8, "s2": 8, "s3": 8}, normals=True)
    group = SimpleNamespace(name="Old", structural_elements=[SimpleNamespace(name=n) for n in ("s3", "s2", "s1")],
                            get_interpolation_params=lambda: SimpleNamespace(nelements=5000, regularisation=0.1,
                                                                            orientation_weight=1.0))
    kwargs = dict(group=group, extent=EXTENT, group_surface_points_df=elements.surface_points,
                  group_orientations_points_df=elements.orientations)
    plain = fit(**kwargs)
    empty = FaultDriftTerms(faults=[], mode=FaultOffsetMode.DAMPED_LINEAR, extent=EXTENT)
    ours = fit(**kwargs, fault_drift=empty)
    pts = RegularGrid(extent=EXTENT, resolution=(10, 8, 6)).grid_coordinates
    np.testing.assert_allclose(ours.evaluate(pts), plain.evaluate(pts), atol=2e-3)   # values 1..3
    np.testing.assert_array_equal(ours.fault_coefficients, np.zeros(0))


@pytest.mark.parametrize("mode", DRIFT_MODES, ids=lambda m: m.value)
@LOOP_METHODS
def test_loopstructural_models_a_data_poor_hanging_wall(grid, mode, method):
    """Two hanging-wall points, as for the other methods: strict domains refuse it."""
    elements, faults = make_inputs({"s2": 2}, normals=True)
    frame = run(grid, elements, faults, method, mode)
    assert accuracy(frame, grid, side="FW") >= 0.95
    assert accuracy(frame, grid, side="HW") >= 0.88
    assert frame["Old"].fault_offsets["F1"]["throw_median"] == pytest.approx(120.0, rel=0.4)


@LOOP_METHODS
def test_loopstructural_offsets_match_the_data_with_rich_data(grid, method):
    """24 hanging-wall points: the offset is the true 120 m (0.8 surface spacings) and the
    model is better than strict domains with the same data."""
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8}, normals=True, hw_normals=True, seed=1)
    drift = run(grid, elements, faults, method, FaultOffsetMode.CONSTANT)
    strict = run(grid, elements, faults, method, FaultOffsetMode.SEPARATE_DOMAINS)
    assert drift["Old"].fault_offsets["F1"]["offset_value"] == pytest.approx(0.8, abs=0.1)
    assert accuracy(drift, grid, side="HW") >= 0.97
    assert accuracy(drift, grid) >= accuracy(strict, grid)


@LOOP_METHODS
def test_loopstructural_damped_offset_follows_a_varying_throw(grid, method):
    elements, faults = make_inputs({"s2": 6, "s3": 6}, throw=varying_throw, seed=4, normals=True)
    const = run(grid, elements, faults, method, FaultOffsetMode.CONSTANT)
    damped = run(grid, elements, faults, method, FaultOffsetMode.DAMPED_LINEAR)
    assert accuracy(damped, grid, varying_throw, side="HW") >= 0.95
    assert accuracy(damped, grid, varying_throw, side="HW") > accuracy(const, grid, varying_throw, side="HW")
    t = damped["Old"].fault_offsets["F1"]
    assert t["throw_max"] - t["throw_min"] > 40.0                       # true: 150 m change


@LOOP_METHODS
def test_loopstructural_fault_offset_on_an_octree_grid(octree, method):
    elements, faults = make_inputs({"s2": 2}, normals=True)
    frame = run(octree, elements, faults, method, FaultOffsetMode.CONSTANT, extract_meshes=True)
    centers = frame.cells.centers(octree)
    volume = 8.0 ** (octree.max_level - frame.cells.level.astype(float))
    hw = hanging_wall(centers)
    right = frame.lith_block == expected_units_at(centers)
    regular_grid = RegularGrid(extent=EXTENT, resolution=octree.finest_resolution)
    regular = run(regular_grid, elements, faults, method, FaultOffsetMode.CONSTANT)
    assert np.average(right[~hw], weights=volume[~hw]) >= 0.95
    assert np.average(right[hw], weights=volume[hw]) >= accuracy(regular, regular_grid, side="HW") - 0.02
    assert frame["Old"].fault_offsets["F1"]["offset_value"] == pytest.approx(
        regular["Old"].fault_offsets["F1"]["offset_value"], abs=0.1)


@LOOP_METHODS
def test_loopstructural_fault_offset_in_real_world_coordinates(grid, method):
    """LoopStructural keeps its support in shifted and scaled coordinates: the fault terms must be
    placed in model coordinates (the test model starts at 0, where both agree). Same model, moved to
    UTM-like coordinates: same offset."""
    elements, faults = make_inputs({"s2": 2}, normals=True)
    shift = np.array([400_000.0, 5_600_000.0, 0.0])

    def moved(df):
        out = df.copy()
        out[["X", "Y", "Z"]] += shift
        return out

    elements_m = InputData_StructuralElements(name="moved", mapping_object=elements.mapping_object,
                                              surface_points=moved(elements.surface_points),
                                              orientations=moved(elements.orientations))
    faults_m = InputData_FaultElements(name="moved", fault_names=["F1"],
                                       fault_surface_points=moved(faults.fault_surface_points),
                                       fault_orientations=moved(faults.fault_orientations))
    extent_m = tuple(v + shift[i // 2] for i, v in enumerate(EXTENT))
    grid_m = RegularGrid(extent=extent_m, resolution=RES)
    frame = general.build_structural_frame(input_data_elements=elements_m, grid=grid_m,
                                           fault_model_results=gf.compute_fault_domains(
                                               gf.build_fault_frame(faults_m, grid_m)))
    frame["Old"].set_interpolation_method(method)
    frame.fault_offset_mode = FaultOffsetMode.CONSTANT
    frame = general.compute_structural_model(frame, extract_meshes=False).structural_frame
    reference = run(grid, elements, faults, method, FaultOffsetMode.CONSTANT)
    assert frame["Old"].fault_offsets["F1"]["offset_value"] == pytest.approx(
        reference["Old"].fault_offsets["F1"]["offset_value"], abs=0.02)
    assert np.mean(frame.lith_block == reference.lith_block) >= 0.99


def test_meshes_are_extracted_with_a_drift(grid):
    elements, faults = make_inputs({"s2": 3})
    frame = run(grid, elements, faults, InterpolationMethod.RADIAL_BASIS_FUNCTION, FaultOffsetMode.DAMPED_LINEAR,
                extract_meshes=True)
    for elem in frame["Old"].structural_elements:
        for mesh_type in ("masked", "extended", "extended_masked"):
            verts, faces = elem.get_mesh(mesh_type)
            assert len(faces) > 0, (elem.name, mesh_type)


def test_methods_without_drift_support_are_refused(grid, monkeypatch):
    """All methods support the offset options now; a method without it (as a future one might be)
    is refused by the validation."""
    method = InterpolationMethod.PIECEWISE_LINEAR
    monkeypatch.delitem(general.fault_drift_fit_dispatch, method)
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8})
    frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                           fault_model_results=fault_model(grid, faults))
    frame["Old"].set_interpolation_method(method)
    frame.fault_offset_mode = FaultOffsetMode.CONSTANT
    with pytest.raises(ValueError, match="cannot do yet"):
        general.validate_interpolation_inputs(frame=frame, fault_frame=frame.fault_frame)


@pytest.mark.parametrize("method", [InterpolationMethod.UNIVERSAL_KRIGING, InterpolationMethod.RADIAL_BASIS_FUNCTION,
                                    PLI, FDI], ids=lambda m: m.name)
def test_a_fault_without_data_on_one_side_gets_no_offset(grid, method, caplog, capsys):
    """No hanging-wall data at all: the offset is undetermined. The fault gets no offset term (warned,
    shown in the report) instead of a singular system (kernel methods: least-squares fallback that
    spoils the fit) or an arbitrary offset (damped LoopStructural system). The footwall is unaffected;
    the hanging wall continues the footwall layers without an offset."""
    elements, faults = make_inputs({}, normals=True)
    frame = run(grid, elements, faults, method, FaultOffsetMode.CONSTANT)
    assert frame["Old"].fault_offsets == {"F1": {"offset_value": 0.0, "not_estimable": 1.0}}
    assert any("fault 'F1': no offset estimated, because all surface points of the group lie on one side"
               in r.getMessage() for r in caplog.records)
    assert accuracy(frame, grid, side="FW") >= 0.95
    no_fault = expected_units_at(grid.grid_coordinates, throw=lambda y: np.zeros_like(np.asarray(y, dtype=float)))
    hw = hanging_wall(grid.grid_coordinates)
    assert float((frame.lith_block.ravel() == no_fault)[hw].mean()) >= 0.8          # fold extrapolated: ~0.86-0.88
    frame.detailed_report()
    assert "F1: no offset (the data of the group cannot determine it" in capsys.readouterr().out

def test_without_a_fault_model_the_offset_option_changes_nothing(grid, caplog):
    """... and Python users are warned that it has no effect."""
    elements, _ = make_inputs({"s1": 8, "s2": 8, "s3": 8})
    results = []
    for mode in (FaultOffsetMode.SEPARATE_DOMAINS, FaultOffsetMode.CONSTANT):
        frame = general.build_structural_frame(input_data_elements=elements, grid=grid)
        frame["Old"].set_interpolation_method(InterpolationMethod.UNIVERSAL_KRIGING)
        frame.fault_offset_mode = mode
        caplog.clear()
        results.append(general.compute_structural_model(frame, extract_meshes=False).structural_frame)
        warned = any("has no effect: the model has no fault model" in r.getMessage() for r in caplog.records)
        assert warned == (mode == FaultOffsetMode.CONSTANT)
    np.testing.assert_array_equal(results[0].lith_block, results[1].lith_block)
    assert results[1]["Old"].fault_offsets is None


def test_offset_option_without_an_active_fault_is_warned(grid, caplog):
    """A fault model whose fault cuts no group (fault activity): the option has no effect."""
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8})
    frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                           fault_model_results=fault_model(grid, faults))
    frame.fault_activity["F1"] = len(frame.structural_groups)          # active for no group
    frame.fault_offset_mode = FaultOffsetMode.CONSTANT
    general.compute_structural_model(frame, extract_meshes=False)
    assert any("no group is cut by an active fault" in r.getMessage() for r in caplog.records)


def test_fault_offset_given_as_text(grid):
    """Python users may assign a plain string: a valid one works, a typo gets a clear error."""
    elements, faults = make_inputs({"s2": 3})
    frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                           fault_model_results=fault_model(grid, faults))
    frame.fault_offset_mode = "constant"
    with pytest.raises(ValueError, match="Unknown fault offset 'constant'.*'constant_offset'"):
        general.compute_structural_model(frame, extract_meshes=False)
    frame.fault_offset_mode = "constant_offset"
    result = general.compute_structural_model(frame, extract_meshes=False).structural_frame
    assert result.fault_offset_mode is FaultOffsetMode.CONSTANT
    assert set(result["Old"].fault_offsets) == {"F1"}


def test_pre_check_reports_an_unsupported_method(grid):
    """The component's pre-check (check_interpolation_inputs) knows the fault_offset option."""
    from core.structural_modeling_components.structural_workbench_components import check_interpolation_inputs
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8})
    fm = fault_model(grid, faults)
    check_interpolation_inputs(elements, grid, fm, None, FaultOffsetMode.SEPARATE_DOMAINS.value)
    # default method of build_structural_frame is RBF -> supported; a too-small hanging wall passes with drift
    elements_poor, _ = make_inputs({"s2": 2})
    with pytest.raises(ValueError):
        check_interpolation_inputs(elements_poor, grid, fm, None, FaultOffsetMode.SEPARATE_DOMAINS.value)
    check_interpolation_inputs(elements_poor, grid, fm, None, FaultOffsetMode.CONSTANT.value)


def test_component_runs_with_a_fault_offset(grid):
    from core.structural_modeling_components.structural_workbench_components import structural_modeling
    elements, faults = make_inputs({"s2": 3})
    result = structural_modeling(elements, grid, fault_model(grid, faults), None,
                                 FaultOffsetMode.DAMPED_LINEAR.value)
    frame = result.structural_frame
    assert frame.fault_offset_mode == FaultOffsetMode.DAMPED_LINEAR
    assert accuracy(frame, grid, side="HW") >= 0.85


def test_result_with_fault_offsets_survives_a_json_round_trip(grid):
    elements, faults = make_inputs({"s2": 3})
    frame = run(grid, elements, faults, InterpolationMethod.UNIVERSAL_KRIGING, FaultOffsetMode.CONSTANT)
    result = StructuralModelResults(structural_frame=frame)
    # what the Workbench runner does (as in test_cell_layout.runner_round_trip)
    from pydantic_core import to_jsonable_python
    import json
    back = StructuralModelResults(**json.loads(json.dumps(to_jsonable_python(result))))
    assert back.structural_frame.fault_offset_mode == FaultOffsetMode.CONSTANT
    assert back.structural_frame["Old"].fault_offsets == frame["Old"].fault_offsets


# --- Octree Grid ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def octree() -> OctreeGrid:
    # finest cells 20 x 16 x 12 (asymmetric)
    return OctreeGrid(extent=EXTENT, base_resolution=(5, 4, 3), max_level=2)


@pytest.mark.parametrize("mode", DRIFT_MODES, ids=lambda m: m.value)
@pytest.mark.parametrize("method", [InterpolationMethod.UNIVERSAL_KRIGING, InterpolationMethod.RADIAL_BASIS_FUNCTION],
                         ids=lambda m: m.name)
def test_fault_offset_on_an_octree_grid(octree, method, mode):
    """The data-poor hanging wall on an Octree Grid: same quality and offsets as on the regular grid."""
    elements, faults = make_inputs({"s2": 2})
    frame = run(octree, elements, faults, method, mode, extract_meshes=True)
    centers = frame.cells.centers(octree)
    volume = 8.0 ** (octree.max_level - frame.cells.level.astype(float))
    hw = hanging_wall(centers)
    right = frame.lith_block == expected_units_at(centers)
    regular_grid = RegularGrid(extent=EXTENT, resolution=octree.finest_resolution)
    regular = run(regular_grid, elements, faults, method, mode)
    assert np.average(right[~hw], weights=volume[~hw]) >= 0.95
    assert np.average(right[hw], weights=volume[hw]) >= accuracy(regular, regular_grid, side="HW") - 0.02
    assert frame["Old"].fault_offsets["F1"]["throw_median"] == pytest.approx(120.0, rel=0.4)
    for elem in frame["Old"].structural_elements:
        assert len(elem.get_mesh("masked")[1]) > 0
    assert frame["Old"].fault_offsets["F1"]["offset_value"] == pytest.approx(
        regular["Old"].fault_offsets["F1"]["offset_value"], abs=0.1)


def test_detailed_report_shows_the_fault_offsets(grid, capsys):
    elements, faults = make_inputs({"s2": 3})
    frame = run(grid, elements, faults, InterpolationMethod.UNIVERSAL_KRIGING, FaultOffsetMode.DAMPED_LINEAR)
    frame.detailed_report()
    out = capsys.readouterr().out
    assert "Fault offset: damped_linear_offset" in out
    assert "Fault throws (estimated, in model units):" in out
    assert "F1: about" in out and "along the fault" in out
    assert " m " not in out and "offset 0" not in out        # unit-agnostic, no scalar field jump
    strict = run(grid, *make_inputs({"s1": 8, "s2": 8, "s3": 8}), InterpolationMethod.UNIVERSAL_KRIGING,
                 FaultOffsetMode.SEPARATE_DOMAINS)
    strict.detailed_report()
    out = capsys.readouterr().out
    assert "Fault offset: separate_domains" in out and "Fault throws" not in out


def test_detailed_report_in_kilometres_keeps_the_digits(capsys):
    """A model in km has throws below 1: they must not be rounded to 0."""
    from core.structural_modeling_components.structural_objects.structural_objects import StructuralFrame
    group = SimpleNamespace(fault_offsets={"F1": {"offset_value": 0.8, "throw_min": 0.092, "throw_median": 0.111,
                                                  "throw_max": 0.131},
                                           "F2": {"offset_value": 0.3}})
    lines = StructuralFrame._fault_offset_report_lines(group)
    assert any("F1: about 0.111 (0.092 to 0.131 along the fault)" in line for line in lines)
    assert any("F2: not measured" in line for line in lines)


# --- together with fault damage zones -------------------------------------------------------------

def _plane_distance(grid) -> np.ndarray:
    return np.abs((grid.grid_coordinates - CENTRE) @ NORMAL).reshape(tuple(grid.resolution))


@pytest.mark.parametrize("cuts_basement", [True, False], ids=["cuts_basement", "ends_at_basement"])
@pytest.mark.parametrize("mode", DRIFT_MODES, ids=lambda m: m.value)
def test_damage_zone_with_a_fault_offset(grid, mode, cuts_basement):
    """A damage zone works the same on a model interpolated across its fault as with strict domains."""
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8})
    results = {}
    for m in (FaultOffsetMode.SEPARATE_DOMAINS, mode):
        frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                               fault_model_results=fault_model(grid, faults))
        frame["Old"].set_interpolation_method(InterpolationMethod.UNIVERSAL_KRIGING)
        frame.set_fault_damage_zone("F1", 40.0)
        frame.set_fault_cuts_basement("F1", cuts_basement)
        frame.fault_offset_mode = m
        results[m] = general.compute_structural_model(frame, extract_meshes=True).structural_frame
    strict, drift = results[FaultOffsetMode.SEPARATE_DOMAINS], results[mode]
    zone = drift.get_damage_zone("F1")
    in_zone = drift.lith_block == zone.id
    assert in_zone.any()
    assert np.all(_plane_distance(grid)[in_zone] <= 40.0 + 1e-6)
    # the same zone as with strict domains, and the formations outside it right
    strict_zone = strict.lith_block == strict.get_damage_zone("F1").id
    assert np.mean(in_zone != strict_zone) < 0.01
    outside = _plane_distance(grid) > 40.0
    assert np.mean((drift.lith_block == expected_units(grid))[outside]) > 0.97
    verts, faces = zone.get_mesh("masked")
    assert len(faces) > 0


def test_poor_hanging_wall_with_a_damage_zone(grid):
    """The data-poor case strict domains refuse, now with a damage zone."""
    elements, faults = make_inputs({"s2": 2})
    frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                           fault_model_results=fault_model(grid, faults))
    frame["Old"].set_interpolation_method(InterpolationMethod.RADIAL_BASIS_FUNCTION)
    frame.set_fault_damage_zone("F1", 40.0)
    frame.fault_offset_mode = FaultOffsetMode.DAMPED_LINEAR
    out = general.compute_structural_model(frame, extract_meshes=True).structural_frame
    zone_id = out.get_damage_zone("F1").id
    expected = expected_units(grid)
    outside = _plane_distance(grid) > 40.0 + max(grid.spacing)
    assert np.mean((out.lith_block == expected)[outside]) > 0.9
    assert np.array_equal(out.lith_block == zone_id, _plane_distance(grid) <= 40.0) or \
        np.mean((out.lith_block == zone_id) != (_plane_distance(grid) <= 40.0)) < 0.01
