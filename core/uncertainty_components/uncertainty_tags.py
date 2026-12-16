"""
Uncertainty tags: which inputs may be varied in an uncertainty analysis.

A tag is metadata on a field of a Pydantic model or Pydantic dataclass. It
changes nothing in how the field is validated, serialized, shown in the
Workbench or used by a component. A tag says:

- what kind of input it marks (``kind``) and the distribution of the perturbation
  (``distribution``, filled in from the kind if left out);
- the workflow step it belongs to (``group``), needed later to split the output
  uncertainty by step;
- optionally a suggested default spread, used as the starting point when the
  user switches the input from "fixed" to "uncertain".

For a start only the structural input data is tagged: surface point positions
and orientations, the main source of structural uncertainty in the literature.
Interpolation parameters and simulation parameters are deliberately not tagged
yet (custom simulation input files can describe entirely different problems).

Tagging a field::

    surface_points: Annotated[PandasDataFrame, Field(json_schema_extra=uncertainty_tag(
        kind=UncertaintyKind.POINT_POSITIONS, group=UncertaintyGroup.STRUCTURE, unit="model units"))]

``tagged_fields`` lists the tagged fields of a model, including nested models
and dictionaries of models, with their paths.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.fields import FieldInfo

#: Key under which the tag is stored in a field's ``json_schema_extra``.
UNCERTAINTY_KEY: str = "uncertainty"


class UncertaintyKind(StrEnum):
    """What a tagged input holds, which decides how it is perturbed."""

    # A table of points with columns X, Y, Z: each point is moved by a random offset.
    POINT_POSITIONS = "point_positions"
    # A table of orientations with gradient columns G_x, G_y, G_z: each orientation is
    # tilted by a random angle (perturbing the pole vector, not dip and azimuth).
    ORIENTATIONS = "orientations"


class Distribution(StrEnum):
    """Distribution of the random perturbation."""

    # Normal (Gaussian) offsets of each coordinate; spread = standard deviation.
    NORMAL = "normal"
    # von Mises-Fisher distribution of the pole vector on the sphere (Pakyuz-Charrier et al.
    # 2018, Solid Earth 9, 385); spread = angle within which 95 % of the perturbed poles lie,
    # converted to the concentration kappa = ln(20) / (1 - cos(angle)) (e.g. 14 deg -> kappa ~ 100).
    VON_MISES_FISHER = "von_mises_fisher"


class UncertaintyGroup(StrEnum):
    """Workflow step an input belongs to (for splitting the output uncertainty by step)."""

    STRUCTURE = "structure"
    MESH = "mesh"
    PHYSICS = "physics"


class SpreadType(StrEnum):
    """What the suggested ``spread`` means."""

    ABSOLUTE = "absolute"            # standard deviation in the unit of the input
    ANGLE_DEGREES = "angle_degrees"  # angle (degrees) within which 95 % of the perturbed orientations lie


class PositionCorrelation(StrEnum):
    """How the random shifts of the points of one table are related."""

    # Every point gets its own random shift (Pakyuz-Charrier et al. 2018; GemPy 1.0).
    INDEPENDENT = "independent"
    # All points of one formation (for fault input data: of one fault) get the same random
    # shift, so the surface keeps its shape and only moves (Stamm et al. 2019, Solid Earth 10, 2015).
    PER_FORMATION = "per_formation"


class SourceKind(StrEnum):
    """
    Where a tagged value enters a composed workflow (design plan 2.3b). Tagged values are
    perturbed there, once per realization, and never on the connections inside the workflow.
    """

    # A port of the composed workflow: the value comes from outside.
    PORT = "port"
    # A setting of a component inside the workflow: a form value or an unconnected argument.
    SETTING = "setting"
    # The output of a component without connected inputs inside the workflow, e.g. a loader.
    OUTPUT = "output"


class PositionSpread(BaseModel):
    """
    Spread of point positions, set by the user for one tagged table.

    Attributes:
        horizontal: Standard deviation of the shift in X and in Y (each), in model units.
            0 keeps X and Y fixed.
        vertical: Standard deviation of the shift in Z, in model units. 0 keeps Z fixed.
            Varying only Z (horizontal = 0) is the usual choice for layered units picked
            in boreholes or seismic data.
        correlation: Whether every point moves on its own, or all points of a formation
            move together.

    A plain number as the spread of a point table means the same in all directions,
    every point on its own: ``PositionSpread(horizontal=s, vertical=s)``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    horizontal: float = Field(0.0, ge=0.0)
    vertical: float = Field(0.0, ge=0.0)
    correlation: PositionCorrelation = PositionCorrelation.INDEPENDENT

    @classmethod
    def from_value(cls, value: "float | PositionSpread") -> "PositionSpread":
        """A PositionSpread from a PositionSpread or a plain number (same in all directions)."""
        if isinstance(value, PositionSpread):
            return value
        if value < 0:
            raise ValueError(f"The position spread must not be negative, got {value}.")
        return cls(horizontal=float(value), vertical=float(value))


#: The spread type each kind uses.
SPREAD_TYPE_OF_KIND: Dict[UncertaintyKind, SpreadType] = {
    UncertaintyKind.POINT_POSITIONS: SpreadType.ABSOLUTE,
    UncertaintyKind.ORIENTATIONS: SpreadType.ANGLE_DEGREES,
}

#: The distributions allowed for each kind; the first one is the default.
DISTRIBUTIONS_OF_KIND: Dict[UncertaintyKind, Tuple[Distribution, ...]] = {
    UncertaintyKind.POINT_POSITIONS: (Distribution.NORMAL,),
    UncertaintyKind.ORIENTATIONS: (Distribution.VON_MISES_FISHER,),
}


class UncertaintyTag(BaseModel):
    """
    Uncertainty metadata of one input.

    Attributes:
        kind: What the input holds.
        distribution: Distribution of the perturbation; one of ``DISTRIBUTIONS_OF_KIND[kind]``
            (filled in with the default if left out).
        group: Workflow step it belongs to.
        unit: Unit of the spread, for display (e.g. "model units", "degrees").
        spread: Suggested default spread (see ``spread_type``), or None if there is
            no sensible general default (e.g. position errors depend on the data source).
        spread_type: What ``spread`` means; fixed by ``kind`` (filled in if left out).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: UncertaintyKind
    distribution: Optional[Distribution] = None
    group: UncertaintyGroup
    unit: str = ""
    spread: Optional[float] = Field(None, gt=0.0)
    spread_type: Optional[SpreadType] = None

    @model_validator(mode="after")
    def _distribution_and_spread_type_follow_kind(self) -> "UncertaintyTag":
        allowed = DISTRIBUTIONS_OF_KIND[self.kind]
        if self.distribution is None:
            object.__setattr__(self, "distribution", allowed[0])
        elif self.distribution not in allowed:
            names = ", ".join(d.value for d in allowed)
            raise ValueError(f"A {self.kind.value} input takes the distribution(s) {names}.")
        expected = SPREAD_TYPE_OF_KIND[self.kind]
        if self.spread_type is None:
            object.__setattr__(self, "spread_type", expected)
        elif self.spread_type != expected:
            raise ValueError(f"A {self.kind.value} input needs spread_type '{expected.value}'.")
        return self


def uncertainty_tag(**kwargs: Any) -> Dict[str, Dict[str, Any]]:
    """
    Build the ``json_schema_extra`` value that tags a field.

    The arguments are those of :class:`UncertaintyTag`; they are validated here, so a
    wrong tag fails when the module is imported, not when an ensemble runs.
    """
    return {UNCERTAINTY_KEY: UncertaintyTag(**kwargs).model_dump(mode="json")}


def tag_of_field(field: FieldInfo) -> Optional[UncertaintyTag]:
    """The uncertainty tag of a field, or None if it is not tagged."""
    extra = field.json_schema_extra
    if not isinstance(extra, dict) or UNCERTAINTY_KEY not in extra:
        return None
    return UncertaintyTag.model_validate(extra[UNCERTAINTY_KEY])


@dataclass(frozen=True)
class TaggedField:
    """
    A tagged input found in a model.

    Attributes:
        path: Location in the model, e.g. ``"surface_points"`` or ``"root.data[*].points"``
            (``[*]`` = for every key of a dictionary).
        tag: The uncertainty tag.
        description: The field's description, if any.
    """

    path: str
    tag: UncertaintyTag
    description: Optional[str]


def _fields_of(model: Any) -> Dict[str, FieldInfo]:
    """The Pydantic fields of a Pydantic model or Pydantic dataclass ({} for anything else)."""
    if not isinstance(model, type):
        return {}
    if issubclass(model, BaseModel):
        return dict(model.model_fields)
    return dict(getattr(model, "__pydantic_fields__", None) or {})


def _nested_model(annotation: Any) -> Tuple[Optional[type], str]:
    """
    The Pydantic model (or dataclass) inside an annotation and how to reach it.

    Returns (model, suffix): suffix "" for a model field, "[*]" for a dictionary of models,
    (None, "") otherwise. ``Optional[Model]`` counts as Model.
    """
    origin = typing.get_origin(annotation)
    if origin is typing.Union:
        members = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _nested_model(members[0]) if len(members) == 1 else (None, "")
    if _fields_of(annotation):
        return annotation, ""
    if origin is dict:
        args = typing.get_args(annotation)
        if len(args) == 2 and _fields_of(args[1]):
            return args[1], "[*]"
    return None, ""


def tagged_fields(model: type, prefix: str = "") -> List[TaggedField]:
    """
    All tagged fields of a Pydantic model or dataclass, including nested ones.

    Args:
        model: The model class.
        prefix: Path prefix (used for recursion).

    Returns:
        The tagged fields in declaration order.
    """
    found: List[TaggedField] = []
    for name, field in _fields_of(model).items():
        path = f"{prefix}{name}"
        tag = tag_of_field(field)
        if tag is not None:
            found.append(TaggedField(path=path, tag=tag, description=field.description))
            continue
        nested, suffix = _nested_model(field.annotation)
        if nested is not None:
            found.extend(tagged_fields(nested, prefix=f"{path}{suffix}."))
    return found


@dataclass(frozen=True)
class TaggedValue:
    """
    A tagged input found in an actual value (not just in its type).

    Attributes:
        path: Concrete location, e.g. ``"surface_points"`` or ``"interpolation[Strat_Series1].smoothing"``
            (a dictionary key in square brackets).
        tag: The uncertainty tag.
        description: The field's description, if any.
        present: False if the field is empty (None), e.g. a model without orientations.
    """

    path: str
    tag: UncertaintyTag
    description: Optional[str]
    present: bool


def tagged_values(value: Any, prefix: str = "") -> List[TaggedValue]:
    """
    The tagged fields of an actual value, resolved on what it contains.

    Unlike :func:`tagged_fields`, which reads the class, this walks the value: nested
    objects are read from their actual class (so a parameter object of one interpolation
    method gives that method's tags only), and dictionaries give one entry per key that
    exists. Empty tagged fields are returned with ``present=False``.

    Args:
        value: An instance of a Pydantic model or Pydantic dataclass (anything else gives []).
        prefix: Path prefix (used for recursion).

    Returns:
        The tagged values in declaration order.
    """
    found: List[TaggedValue] = []
    for name, field in _fields_of(type(value)).items():
        path = f"{prefix}{name}"
        child = getattr(value, name, None)
        tag = tag_of_field(field)
        if tag is not None:
            found.append(TaggedValue(path=path, tag=tag, description=field.description, present=child is not None))
        elif isinstance(child, dict):
            for key, item in child.items():
                found.extend(tagged_values(item, prefix=f"{path}[{key}]."))
        elif child is not None:
            found.extend(tagged_values(child, prefix=f"{path}."))
    return found
