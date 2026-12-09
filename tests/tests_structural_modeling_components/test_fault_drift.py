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


def make_inputs(hw_plan: dict, throw=constant_throw, seed: int = 0, fw_per_surface: int = 10,
                young_group: bool = False):
    """Structural and fault input data. ``hw_plan``: surface -> number of hanging-wall points."""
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
    assert offsets["F1"]["throw_median_m"] == pytest.approx(120.0, rel=0.4)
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
    assert t_damped["throw_max_m"] - t_damped["throw_min_m"] > 40.0          # true: 150 m change, damped
    assert t_const["throw_max_m"] - t_const["throw_min_m"] < t_damped["throw_max_m"] - t_damped["throw_min_m"]


@pytest.mark.parametrize("method", [InterpolationMethod.UNIVERSAL_KRIGING, InterpolationMethod.RADIAL_BASIS_FUNCTION],
                         ids=lambda m: m.name)
def test_damped_offset_stays_nearly_constant_with_few_points(grid, method):
    """Constant 120 m throw, 4 hanging-wall points: the damped offset must not run away (an undamped one
    would). The accuracy is limited by the fold far from the fault, where the hanging wall has no data."""
    elements, faults = make_inputs({"s2": 4}, throw=constant_throw, seed=5)
    damped = run(grid, elements, faults, method, FaultOffsetMode.DAMPED_LINEAR)
    assert accuracy(damped, grid, side="HW") >= 0.93
    t = damped["Old"].fault_offsets["F1"]
    assert 90.0 < t["throw_min_m"] and t["throw_max_m"] < 150.0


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
    assert throw["throw_median_m"] == pytest.approx(120.0, rel=0.3)
    assert throw["throw_max_m"] - throw["throw_min_m"] < 60.0          # stays close to constant


def test_geoinr_damped_offset_follows_a_varying_throw(grid):
    elements, faults = make_inputs({"s2": 6, "s3": 6}, throw=varying_throw, seed=4)
    const = _run_geoinr(grid, elements, faults, FaultOffsetMode.CONSTANT)
    damped = _run_geoinr(grid, elements, faults, FaultOffsetMode.DAMPED_LINEAR)
    assert accuracy(damped, grid, varying_throw, side="HW") > accuracy(const, grid, varying_throw, side="HW") + 0.02
    t = damped["Old"].fault_offsets["F1"]
    assert t["throw_max_m"] - t["throw_min_m"] > 60.0                  # true: 50 -> 200 m


def test_meshes_are_extracted_with_a_drift(grid):
    elements, faults = make_inputs({"s2": 3})
    frame = run(grid, elements, faults, InterpolationMethod.RADIAL_BASIS_FUNCTION, FaultOffsetMode.DAMPED_LINEAR,
                extract_meshes=True)
    for elem in frame["Old"].structural_elements:
        for mesh_type in ("masked", "extended", "extended_masked"):
            verts, faces = elem.get_mesh(mesh_type)
            assert len(faces) > 0, (elem.name, mesh_type)


@pytest.mark.parametrize("method", [InterpolationMethod.FINITE_DIFFERENCES, InterpolationMethod.UNIVERSAL_COKRIGING,
                                    InterpolationMethod.PIECEWISE_LINEAR],
                         ids=lambda m: m.name)
def test_methods_without_drift_support_are_refused(grid, method):
    elements, faults = make_inputs({"s1": 8, "s2": 8, "s3": 8})
    frame = general.build_structural_frame(input_data_elements=elements, grid=grid,
                                           fault_model_results=fault_model(grid, faults))
    frame["Old"].set_interpolation_method(method)
    frame.fault_offset_mode = FaultOffsetMode.CONSTANT
    with pytest.raises(ValueError, match="cannot do yet"):
        general.validate_interpolation_inputs(frame=frame, fault_frame=frame.fault_frame)


def test_without_a_fault_model_the_offset_option_changes_nothing(grid):
    elements, _ = make_inputs({"s1": 8, "s2": 8, "s3": 8})
    results = []
    for mode in (FaultOffsetMode.SEPARATE_DOMAINS, FaultOffsetMode.CONSTANT):
        frame = general.build_structural_frame(input_data_elements=elements, grid=grid)
        frame["Old"].set_interpolation_method(InterpolationMethod.UNIVERSAL_KRIGING)
        frame.fault_offset_mode = mode
        results.append(general.compute_structural_model(frame, extract_meshes=False).structural_frame)
    np.testing.assert_array_equal(results[0].lith_block, results[1].lith_block)
    assert results[1]["Old"].fault_offsets is None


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
    assert frame["Old"].fault_offsets["F1"]["throw_median_m"] == pytest.approx(120.0, rel=0.4)
    for elem in frame["Old"].structural_elements:
        assert len(elem.get_mesh("masked")[1]) > 0
    assert frame["Old"].fault_offsets["F1"]["offset_value"] == pytest.approx(
        regular["Old"].fault_offsets["F1"]["offset_value"], abs=0.1)
