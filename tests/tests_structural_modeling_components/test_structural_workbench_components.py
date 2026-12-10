"""Tests of the Workbench pre-check for interpolation input data (Compute Structural Model)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.object_components import InputData_StructuralElements
from core.structural_modeling_components.interpolator_functions.interpolator_parameters import (
    InterpolationMethod, RBFParams)
from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid
from core.structural_modeling_components.structural_workbench_components import (
    StructuralFrameInputOptions, StructuralFrameInputOptions_Frame, StructuralFrameInputOptions_Root,
    check_interpolation_inputs)


def _elements(n_points: int) -> InputData_StructuralElements:
    rng = np.random.default_rng(0)
    return InputData_StructuralElements(
        name="test",
        mapping_object={"Series": ("upper", "lower")},
        surface_points=pd.DataFrame({
            "X": rng.uniform(100, 900, n_points),
            "Y": rng.uniform(100, 700, n_points),
            "Z": rng.uniform(100, 500, n_points),
            "formation": (["upper", "lower"] * n_points)[:n_points],
        }),
    )


def _grid() -> RegularGrid:
    return RegularGrid(extent=(0, 1000, 0, 800, 0, 600), resolution=(5, 4, 3))


def _rbf_options(kernel: str) -> StructuralFrameInputOptions:
    return StructuralFrameInputOptions(root=StructuralFrameInputOptions_Root(frame={
        "Series": StructuralFrameInputOptions_Frame(method=InterpolationMethod.RADIAL_BASIS_FUNCTION,
                                                    rbf=RBFParams(kernel=kernel)),
    }))


def test_pre_check_passes_with_enough_points():
    check_interpolation_inputs(_elements(8), _grid())  # must not raise


def test_pre_check_reports_too_few_points_for_default_kernel():
    with pytest.raises(ValueError, match=r"Group 'Series'.*thin_plate_spline.*at least 4 surface points"):
        check_interpolation_inputs(_elements(3), _grid())


def test_pre_check_uses_kernel_from_options():
    check_interpolation_inputs(_elements(3), _grid(), options=_rbf_options("linear"))  # must not raise
    with pytest.raises(ValueError, match="at least 10 surface points"):
        check_interpolation_inputs(_elements(8), _grid(), options=_rbf_options("quintic"))


# -----------------------------------------------------------------------------
# Fault damage zones in the options (smart form, frame, pre-check)
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fault_model():
    """A vertical fault at x = 500 on _grid()."""
    import warnings
    from core.object_components import InputData_FaultElements
    import core.structural_modeling_components.general_faults as general_faults
    ys, zs = np.linspace(50, 750, 5), np.linspace(50, 550, 5)
    sp = pd.DataFrame([{"X": 500.0, "Y": y, "Z": z, "formation": "F"} for y in ys for z in zs])
    ori = sp.assign(G_x=1.0, G_y=0.0, G_z=0.0)
    data = InputData_FaultElements(name="faults", fault_names=["F"], fault_surface_points=sp, fault_orientations=ori)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return general_faults.compute_fault_domains(
            general_faults.build_fault_frame(input_data_fault_elements=data, grid=_grid()))


def _zone_options(margin) -> StructuralFrameInputOptions:
    return StructuralFrameInputOptions(**{"root": {"frame": {"Series": {"method": "Radial Basis Function"}}, "faults": {"F": "<All>"},
                                                   "damage_zones": {"F": margin}}})


def test_saved_options_without_damage_zones_stay_valid():
    options = StructuralFrameInputOptions(**{"root": {"frame": {"Series": {"method": "Radial Basis Function"}}, "faults": {}}})
    assert options.root.damage_zones == {}


def test_smart_form_has_a_margin_field_per_fault(fault_model):
    from core.structural_modeling_components.structural_workbench_components import structural_modeling_smart_options
    form = structural_modeling_smart_options(_elements(8), _grid(), fault_model)
    group = next(c for c in form.inner if getattr(c, "id", None) == "damage_zones")
    fields = [c for c in group.inner if getattr(c, "smart_type", None) == "float"]
    assert [(f.id, f.defaultValue) for f in fields] == [("F", 0.0)]
    assert "F_damage_zone" in fields[0].description


def test_options_give_the_frame_its_damage_zones(fault_model):
    from core.structural_modeling_components.structural_workbench_components import _build_frame_with_options
    frame = _build_frame_with_options(_elements(8), _grid(), fault_model, _zone_options(25.0))
    assert frame.get_damage_zone("F").margin == 25.0
    for margin in (0, 0.0, None):
        assert _build_frame_with_options(_elements(8), _grid(), fault_model, _zone_options(margin)).damage_zones == []



def test_smart_form_lets_each_fault_end_at_the_basement(fault_model):
    from core.structural_modeling_components import structural_workbench_components as swc
    form = swc.structural_modeling_smart_options(_elements(8), _grid(), fault_model)
    group = next(c for c in form.inner if getattr(c, "id", None) == "basement")
    selects = [c for c in group.inner if getattr(c, "id", None) == "F"]
    assert len(selects) == 1
    assert selects[0].options == [swc.FAULT_CUTS_BASEMENT, swc.FAULT_ENDS_AT_BASEMENT]
    assert selects[0].defaultValue == swc.FAULT_CUTS_BASEMENT


def test_options_let_a_fault_end_at_the_basement(fault_model):
    from core.structural_modeling_components import structural_workbench_components as swc
    def options(basement):
        return StructuralFrameInputOptions(**{"root": {"frame": {"Series": {"method": "Radial Basis Function"}},
                                                       "faults": {}, "basement": basement}})
    assert swc._build_frame_with_options(_elements(8), _grid(), fault_model,
                                         options({"F": swc.FAULT_ENDS_AT_BASEMENT})).faults_ending_at_basement == ["F"]
    assert swc._build_frame_with_options(_elements(8), _grid(), fault_model,
                                         options({"F": swc.FAULT_CUTS_BASEMENT})).faults_ending_at_basement == []
    # a saved choice for a fault the fault model no longer has is ignored
    assert swc._build_frame_with_options(_elements(8), _grid(), fault_model,
                                         options({"gone": swc.FAULT_ENDS_AT_BASEMENT})).faults_ending_at_basement == []
    assert StructuralFrameInputOptions(**{"root": {"frame": {}, "faults": {}}}).root.basement == {}  # old saves

def test_pre_check_damage_zones(fault_model):
    from core.structural_modeling_components.structural_workbench_components import pre_check_damage_zones
    pre_check_damage_zones(_elements(8), _grid(), fault_model, _zone_options(25.0))  # must not raise
    pre_check_damage_zones(_elements(8), _grid(), fault_model, _zone_options(0))
    pre_check_damage_zones(_elements(8), _grid(), None, _zone_options(25.0))  # no fault model: nothing to check
    with pytest.raises(ValueError, match="margin"):
        pre_check_damage_zones(_elements(8), _grid(), fault_model, _zone_options(-5.0))
