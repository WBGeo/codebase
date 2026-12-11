"""Uncertainty tags: metadata on inputs that changes no behaviour."""

from typing import Annotated, Dict, Optional

import pandas as pd
import pytest
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from pydantic.dataclasses import dataclass

from core.object_components import InputData_FaultElements, InputData_StructuralElements
from core.structural_modeling_components.interpolator_functions import interpolator_parameters as ip
from core.simulation_components import simulation_workbench_components as swc
from core.uncertainty_components.uncertainty_tags import (
    Distribution,
    SpreadType,
    UncertaintyGroup,
    UncertaintyKind,
    UncertaintyTag,
    tag_of_field,
    tagged_fields,
    uncertainty_tag,
)

POSITIONS = dict(kind=UncertaintyKind.POINT_POSITIONS, group=UncertaintyGroup.STRUCTURE)


# --- the tag itself ---------------------------------------------------------------------

def test_tag_is_read_back_from_the_field_and_appears_in_the_json_schema():
    class M(BaseModel):
        x: float = Field(1.0, json_schema_extra=uncertainty_tag(**POSITIONS, unit="m", spread=5.0))
        y: float = 2.0

    tag = tag_of_field(M.model_fields["x"])
    assert tag == UncertaintyTag(kind="point_positions", group="structure", unit="m", spread=5.0)
    assert tag.spread_type == SpreadType.ABSOLUTE  # filled in from the kind
    assert tag_of_field(M.model_fields["y"]) is None
    assert M.model_json_schema()["properties"]["x"]["uncertainty"]["kind"] == "point_positions"
    assert M(x=3.0).x == 3.0


def test_each_kind_has_its_own_distribution_and_spread_type():
    tag = UncertaintyTag(kind="orientations", group="structure")
    assert (tag.distribution, tag.spread_type) == (Distribution.VON_MISES_FISHER, SpreadType.ANGLE_DEGREES)
    assert UncertaintyTag(kind="point_positions", group="structure").distribution == Distribution.NORMAL
    with pytest.raises(ValidationError, match="takes the distribution"):
        uncertainty_tag(kind="orientations", group="structure", distribution="normal")
    with pytest.raises(ValidationError, match="needs spread_type 'angle_degrees'"):
        uncertainty_tag(kind="orientations", group="structure", spread=10.0, spread_type="absolute")


@pytest.mark.parametrize("kwargs", [
    dict(**POSITIONS, spread=0.0),                       # spread must be positive
    dict(**POSITIONS, sigma=5.0),                        # unknown key
    dict(kind="permeability", group="physics"),          # unknown kind
])
def test_invalid_tags_are_rejected_when_declared(kwargs):
    with pytest.raises(ValidationError):
        uncertainty_tag(**kwargs)


# --- listing tagged fields -----------------------------------------------------------------

def test_nested_models_dictionaries_and_dataclasses_are_listed_with_paths():
    class Points(BaseModel):
        table: Optional[float] = Field(None, json_schema_extra=uncertainty_tag(**POSITIONS))

    @dataclass
    class Holder:
        single: Points
        per_unit: Dict[str, Points]
        maybe: Optional[Points] = None
        other: int = 0

    class Root(BaseModel):
        root: Holder

    assert [f.path for f in tagged_fields(Root)] == [
        "root.single.table", "root.per_unit[*].table", "root.maybe.table"]
    assert tagged_fields(int) == []


# --- what is tagged ------------------------------------------------------------------------

@pytest.mark.parametrize("model, points, orientations", [
    (InputData_StructuralElements, "surface_points", "orientations"),
    (InputData_FaultElements, "fault_surface_points", "fault_orientations"),
])
def test_input_data_tags_point_positions_and_orientations(model, points, orientations):
    fields = {f.path: f.tag for f in tagged_fields(model)}
    assert set(fields) == {points, orientations}
    positions, orientations = fields[points], fields[orientations]
    assert (positions.kind, positions.group, positions.spread) == (
        UncertaintyKind.POINT_POSITIONS, UncertaintyGroup.STRUCTURE, None)  # no general default
    assert (positions.distribution) == Distribution.NORMAL
    assert (orientations.kind, orientations.distribution, orientations.spread, orientations.spread_type) == (
        UncertaintyKind.ORIENTATIONS, Distribution.VON_MISES_FISHER, 14.0, SpreadType.ANGLE_DEGREES)


@pytest.mark.parametrize("model", [
    ip.OKParams, ip.UKParams, ip.RBFParams, ip.GeoINRParams, ip.FDIParams,
    ip.PLIParams, swc.HydrothermalOptions, swc.GolemHydrothermalOptions,
])
def test_nothing_else_is_tagged_yet(model):
    """A restrictive start: interpolation and simulation parameters stay untagged."""
    assert tagged_fields(model) == []


# --- no change in behaviour ----------------------------------------------------------------

def _points():
    return pd.DataFrame({"X": [0.0, 1.0, 2.0], "Y": [0.0, 1.0, 2.0], "Z": [0.0, 1.0, 2.0],
                         "formation": ["a", "a", "b"]})


def test_structural_input_data_is_built_and_round_trips_as_before():
    positional = InputData_StructuralElements("m", {"g": ("a", "b")}, _points())
    assert positional.orientations is None
    orientations = pd.DataFrame({"X": [0.5], "Y": [0.5], "Z": [0.5], "G_x": [0.0], "G_y": [0.0],
                                 "G_z": [1.0], "formation": ["a"]})
    data = InputData_StructuralElements(name="m", mapping_object={"g": "a"}, surface_points=_points(),
                                        orientations=orientations)
    adapter = TypeAdapter(InputData_StructuralElements)
    restored = adapter.validate_json(adapter.dump_json(data))
    assert restored.surface_points.equals(data.surface_points)
    assert restored.orientations.equals(data.orientations)
    assert restored.mapping_object == {"g": ("a",)}


def test_fault_input_data_is_built_and_round_trips_as_before():
    points = pd.DataFrame({"X": [0.0, 1.0, 1.0], "Y": [0.0, 0.0, 1.0], "Z": [0.0, 1.0, 1.0],
                           "formation": ["F1", "F1", "F1"]})
    orientations = pd.DataFrame({"X": [0.5], "Y": [0.5], "Z": [0.5], "G_x": [1.0], "G_y": [0.0],
                                 "G_z": [0.0], "formation": ["F1"]})
    data = InputData_FaultElements("faults", points, orientations, ["F1"])
    adapter = TypeAdapter(InputData_FaultElements)
    restored = adapter.validate_json(adapter.dump_json(data))
    assert restored.fault_surface_points.equals(data.fault_surface_points)
    assert restored.fault_orientations.equals(data.fault_orientations)
    assert restored.fault_names == ["F1"]


def test_14_degrees_correspond_to_the_literature_kappa_of_100():
    """The suggested orientation spread matches the von Mises-Fisher kappa of Pakyuz-Charrier et al. (2018)."""
    import numpy as np
    from scipy.stats import vonmises_fisher

    draws = vonmises_fisher([0.0, 0.0, 1.0], 100.0).rvs(20_000, random_state=0)
    angles = np.degrees(np.arccos(np.clip(draws[:, 2], -1.0, 1.0)))
    assert np.percentile(angles, 95) == pytest.approx(14.0, abs=0.3)
    assert np.log(20.0) / (1.0 - np.cos(np.radians(14.0))) == pytest.approx(100.0, rel=0.02)
