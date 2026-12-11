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
