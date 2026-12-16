"""Finding the tagged inputs that actually occur in a workflow (values, not just types)."""

import typing
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel, Field

from core.object_components import InputData_FaultElements, InputData_StructuralElements
from core.uncertainty_components.perturbation import TaggedInputHook, perturb_tagged_inputs
from core.uncertainty_components.uncertainty_tags import (
    UncertaintyGroup,
    UncertaintyKind,
    tagged_values,
    uncertainty_tag,
)
from core.utility.pydantic_bridge import PandasDataFrame


def _points(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"X": rng.uniform(0, 100, n), "Y": rng.uniform(0, 50, n), "Z": rng.uniform(0, 30, n),
                         "formation": ["a"] * (n // 2) + ["b"] * (n - n // 2)})


def _orientations():
    return pd.DataFrame({"X": [1.0], "Y": [2.0], "Z": [3.0], "G_x": [0.1], "G_y": [0.0], "G_z": [1.0],
                         "formation": ["a"]})


# Two "methods" with different tagged parameters, as interpolation parameters might be later.
class MethodA(BaseModel):
    points: typing.Annotated[Optional[PandasDataFrame], Field(json_schema_extra=uncertainty_tag(
        kind=UncertaintyKind.POINT_POSITIONS, group=UncertaintyGroup.STRUCTURE))] = None
    label: str = "a"


class MethodB(BaseModel):
    poles: typing.Annotated[Optional[PandasDataFrame], Field(json_schema_extra=uncertainty_tag(
        kind=UncertaintyKind.ORIENTATIONS, group=UncertaintyGroup.STRUCTURE))] = None
    label: str = "b"


class PerGroup(BaseModel):
    methods: Dict[str, Union[MethodA, MethodB]]


def test_empty_tagged_fields_are_marked_not_present():
    data = InputData_StructuralElements("m", {"g": ("a", "b")}, _points())  # no orientations
    found = {v.path: v.present for v in tagged_values(data)}
    assert found == {"surface_points": True, "orientations": False}


def test_values_are_resolved_on_their_actual_class_and_per_dictionary_key():
    value = PerGroup(methods={"Series1": MethodA(points=_points()), "Series2": MethodB(poles=_orientations())})
    assert [(v.path, v.tag.kind) for v in tagged_values(value)] == [
        ("methods[Series1].points", UncertaintyKind.POINT_POSITIONS),
        ("methods[Series2].poles", UncertaintyKind.ORIENTATIONS),
    ]
    # switching the method of a group changes what is listed
    value = PerGroup(methods={"Series1": MethodB(poles=_orientations())})
    assert [v.path for v in tagged_values(value)] == ["methods[Series1].poles"]


def test_nested_paths_are_perturbed_and_the_rest_is_kept():
    value = PerGroup(methods={"Series1": MethodA(points=_points()), "Series2": MethodA(points=_points(seed=1))})
    perturbed = perturb_tagged_inputs(value, {"methods[Series1].points": 5.0}, np.random.default_rng(0))
    assert not perturbed.methods["Series1"].points.equals(value.methods["Series1"].points)
    assert perturbed.methods["Series2"].points.equals(value.methods["Series2"].points)
    assert value.methods["Series1"].points.equals(_points())  # input unchanged
    with pytest.raises(ValueError, match="No tagged value"):
        perturb_tagged_inputs(value, {"methods[Series3].points": 5.0}, np.random.default_rng(0))


def test_hook_records_only_inputs_that_reach_a_component():
    structural = InputData_StructuralElements("m", {"g": ("a", "b")}, _points())  # no orientations
    faults = InputData_FaultElements("f", _points(3).assign(formation="F1"), _orientations().assign(formation="F1"),
                                     ["F1"])
    hook = TaggedInputHook()

    def workflow_without_faults(structural_input, fault_input):
        hook("structural_input", structural_input)  # the fault input is never used

    workflow_without_faults(structural, faults)
    assert [(name, v.path) for name, v in hook.found_table()] == [("structural_input", "surface_points")]


def test_hook_perturbs_once_per_input_and_reuses_the_copy():
    structural = InputData_StructuralElements("m", {"g": ("a", "b")}, _points())
    hook = TaggedInputHook({"structural_input": {"surface_points": 3.0, "orientations": 14.0}},
                           np.random.default_rng(0))
    first = hook("structural_input", structural)
    second = hook("structural_input", structural)  # e.g. the same input feeding a second component
    assert first is second
    assert not first.surface_points.equals(structural.surface_points)
    assert first.orientations is None  # empty tagged field skipped
    with pytest.raises(ValueError, match="random number generator"):
        TaggedInputHook({"structural_input": {"surface_points": 3.0}})("structural_input", structural)


# --- places where values enter the workflow (design plan 2.3b) ---------------------------------

class GroupOptions(BaseModel):
    """A component setting with a tagged field, as tagged interpolation parameters would be."""
    points: typing.Annotated[Optional[PandasDataFrame], Field(json_schema_extra=uncertainty_tag(
        kind=UncertaintyKind.POINT_POSITIONS, group=UncertaintyGroup.STRUCTURE))] = None


def test_hook_records_ports_settings_and_outputs_with_their_kind():
    from core.uncertainty_components.uncertainty_tags import SourceKind
    hook = TaggedInputHook()
    hook.port("outside", InputData_StructuralElements("m", {"g": ("a", "b")}, _points()))
    hook.output("Structural Input Data", InputData_StructuralElements("m", {"g": ("a", "b")}, _points(seed=1)))
    hook.setting("Compute Structural Model", "options", GroupOptions(points=_points(seed=2)))
    hook.setting("Compute Structural Model", "extract_meshes", True)  # untagged settings are fine
    assert [(s.kind, s.key, v.path) for s, v in hook.found_sources()] == [
        (SourceKind.PORT, "outside", "surface_points"),
        (SourceKind.OUTPUT, "Structural Input Data", "surface_points"),
        (SourceKind.SETTING, "Compute Structural Model.options", "points"),
    ]
    assert [key for key, _ in hook.found_table()] == ["outside", "Structural Input Data",
                                                      "Compute Structural Model.options"]


def test_hook_perturbs_a_setting_and_a_loader_output_once_per_realization():
    loaded = InputData_StructuralElements("m", {"g": ("a", "b")}, _points())
    options = GroupOptions(points=_points(seed=2))
    hook = TaggedInputHook({"Structural Input Data": {"surface_points": 3.0},
                            "Compute Structural Model.options": {"points": 5.0}}, np.random.default_rng(0))
    data = hook.output("Structural Input Data", loaded)
    setting = hook.setting("Compute Structural Model", "options", options)
    assert not data.surface_points.equals(loaded.surface_points)
    assert not setting.points.equals(options.points) and options.points.equals(_points(seed=2))  # input kept
    assert hook.output("Structural Input Data", loaded) is data  # same place again: same copy
    assert set(hook.applied) == {"Structural Input Data.surface_points", "Compute Structural Model.options.points"}


def test_hook_refuses_a_value_that_already_entered_the_workflow():
    """A hook on a connection inside the workflow would perturb the value a second time."""
    hook = TaggedInputHook({"Structural Input Data": {"surface_points": 3.0}}, np.random.default_rng(0))
    data = hook.output("Structural Input Data", InputData_StructuralElements("m", {"g": ("a", "b")}, _points()))
    with pytest.raises(ValueError, match="already entered the workflow at 'Structural Input Data'"):
        hook.port("structural_input", data)
    recorder = TaggedInputHook()  # the same in record mode, so the nominal run finds the mistake
    data = recorder.output("Structural Input Data", InputData_StructuralElements("m", {"g": ("a", "b")}, _points()))
    with pytest.raises(ValueError, match="not on the connections inside the workflow"):
        recorder.port("structural_input", data)
    from core.structural_modeling_components.interpolator_functions.interpolator_parameters import InterpolationMethod
    recorder.setting("A", "method", InterpolationMethod.RADIAL_BASIS_FUNCTION)  # shared enum members are no problem
    recorder.setting("B", "method", InterpolationMethod.RADIAL_BASIS_FUNCTION)


def test_one_name_cannot_stand_for_two_kinds_of_place():
    hook = TaggedInputHook()
    hook.port("Structural Input Data", InputData_StructuralElements("m", {"g": ("a", "b")}, _points()))
    with pytest.raises(ValueError, match="names two different places"):
        hook.output("Structural Input Data", InputData_StructuralElements("m", {"g": ("a", "b")}, _points()))


def test_ensemble_inputs_saved_before_places_existed_are_ports():
    from core.uncertainty_components.ensemble_types import EnsembleInput
    from core.uncertainty_components.uncertainty_tags import SourceKind
    old = EnsembleInput.model_validate({"input": "structural_input", "path": "surface_points",
                                        "kind": "point_positions", "spread": 20.0})
    assert old.source is SourceKind.PORT
    new = EnsembleInput(input="Structural Input Data", path="surface_points", kind=UncertaintyKind.POINT_POSITIONS,
                        spread=20.0, source=SourceKind.OUTPUT)
    assert EnsembleInput.model_validate_json(new.model_dump_json()) == new
