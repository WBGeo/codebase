"""
Generic perturbation of tagged inputs.

One function per tag kind (see ``uncertainty_tags.UncertaintyKind``) draws a random
version of an input:

- point positions: normal offsets, with one spread horizontally (X and Y) and one
  vertically (Z), either for every point on its own or as one common shift for all
  points of a formation (``PositionSpread``; a plain number = same in all directions);
- orientations: von Mises-Fisher tilt of the pole vector (G_x, G_y, G_z); the spread
  is the angle within which 95 % of the perturbed poles lie.

``perturb_tagged_inputs`` applies them to the tagged values of an object, e.g. a
Structural Input Data object, using a spread per path. ``TaggedInputHook`` is the
"hook" an ensemble runner applies where a value enters the composed workflow (design
plan 2.3b): at a port of the workflow, at a setting of a component inside it, or at the
output of a component without inputs (e.g. a loader). It records which tagged values
actually enter (for the uncertainty setup) and returns a perturbed copy, once per
realization. The components themselves know nothing about uncertainty. Inputs are never
modified.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import vonmises_fisher

from core.uncertainty_components.uncertainty_tags import (
    PositionCorrelation,
    PositionSpread,
    SourceKind,
    UncertaintyKind,
    TaggedValue,
    UncertaintyTag,
    tagged_values,
)

POSITION_COLUMNS = ("X", "Y", "Z")
GRADIENT_COLUMNS = ("G_x", "G_y", "G_z")


def kappa_from_angle_95(angle_degrees: float) -> float:
    """
    von Mises-Fisher concentration for which 95 % of the draws lie within ``angle_degrees``
    of the mean direction: kappa = ln(20) / (1 - cos(angle)) (accurate for kappa above ~5).
    """
    if not 0.0 < angle_degrees < 90.0:
        raise ValueError(f"The orientation spread must be between 0 and 90 degrees, got {angle_degrees}.")
    return float(np.log(20.0) / (1.0 - np.cos(np.radians(angle_degrees))))


#: A spread: a number, or for point positions a PositionSpread.
Spread = Union[float, PositionSpread]

#: Name of the column that groups points for shifts per formation.
FORMATION_COLUMN = "formation"


def perturb_point_positions(points: pd.DataFrame, spread: "float | PositionSpread",
                            rng: np.random.Generator) -> pd.DataFrame:
    """
    Move the points by normal random offsets.

    Args:
        points: Table with columns X, Y, Z (and ``formation`` for shifts per formation);
            other columns are kept unchanged.
        spread: A ``PositionSpread`` (standard deviation horizontally in X and Y,
            vertically in Z, and the correlation), or a plain number: the same standard
            deviation in X, Y and Z, every point on its own.
        rng: Random number generator.

    Returns:
        A perturbed copy of the table.
    """
    spread = PositionSpread.from_value(spread)
    result = points.copy()
    if result.empty:
        return result
    sigma = np.array([spread.horizontal, spread.horizontal, spread.vertical])
    xyz = result[list(POSITION_COLUMNS)].to_numpy(dtype=float)
    if spread.correlation is PositionCorrelation.PER_FORMATION:
        if FORMATION_COLUMN not in result.columns:
            raise ValueError(f"Shifting the points per formation needs a '{FORMATION_COLUMN}' column.")
        # One shift per formation, in the order the formations first appear.
        codes, _ = pd.factorize(result[FORMATION_COLUMN], sort=False)
        if (codes < 0).any():
            raise ValueError("Shifting the points per formation needs a formation for every point.")
        offsets = (rng.standard_normal((codes.max() + 1, 3)) * sigma)[codes]
    else:
        offsets = rng.standard_normal(xyz.shape) * sigma
    result[list(POSITION_COLUMNS)] = xyz + offsets
    return result


def _rotations_from_z(directions: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) that turn the z axis into each unit vector of ``directions``."""
    n = len(directions)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(np.broadcast_to(z, (n, 3)), directions)
    sin = np.linalg.norm(axis, axis=1)
    cos = directions @ z
    rotations = np.empty((n, 3, 3))
    for i in range(n):
        if sin[i] < 1e-12:  # already along +z or -z
            rotations[i] = np.eye(3) if cos[i] > 0 else np.diag([1.0, -1.0, -1.0])
            continue
        k = axis[i] / sin[i]
        cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        rotations[i] = np.eye(3) + sin[i] * cross + (1.0 - cos[i]) * cross @ cross
    return rotations


def perturb_orientations(orientations: pd.DataFrame, angle_95_degrees: float,
                         rng: np.random.Generator) -> pd.DataFrame:
    """
    Tilt every orientation by a von Mises-Fisher random rotation of its pole vector.

    The pole (gradient) vector is perturbed on the sphere, not dip and azimuth separately,
    which would distort the spread for near-horizontal and near-vertical planes
    (Pakyuz-Charrier et al. 2018). The length of each gradient vector is kept.

    Args:
        orientations: Table with columns G_x, G_y, G_z (other columns are kept unchanged).
        angle_95_degrees: Angle within which 95 % of the perturbed poles lie.
        rng: Random number generator.

    Returns:
        A perturbed copy of the table.
    """
    result = orientations.copy()
    if result.empty:
        return result
    gradients = result[list(GRADIENT_COLUMNS)].to_numpy(dtype=float)
    lengths = np.linalg.norm(gradients, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Orientations with a zero gradient vector cannot be perturbed.")
    directions = gradients / lengths[:, None]
    # Draw deviations around the z axis, then turn them onto each pole.
    deviations = vonmises_fisher([0.0, 0.0, 1.0], kappa_from_angle_95(angle_95_degrees)).rvs(
        len(directions), random_state=rng).reshape(-1, 3)
    perturbed = np.einsum("nij,nj->ni", _rotations_from_z(directions), deviations)
    result[list(GRADIENT_COLUMNS)] = perturbed * lengths[:, None]
    return result


#: The perturbation function of each tag kind: (value, spread, rng) -> perturbed copy.
#: Point positions take a float or a PositionSpread, orientations a float (angle in degrees).
PERTURBATIONS: Dict[UncertaintyKind, Callable[..., pd.DataFrame]] = {
    UncertaintyKind.POINT_POSITIONS: perturb_point_positions,
    UncertaintyKind.ORIENTATIONS: perturb_orientations,
}


def perturb(value, tag: UncertaintyTag, spread: Spread, rng: np.random.Generator):
    """Perturb one input according to its tag (None stays None)."""
    if value is None:
        return None
    if isinstance(spread, PositionSpread) and tag.kind is not UncertaintyKind.POINT_POSITIONS:
        raise ValueError(f"A {tag.kind.value} input takes a single spread, not horizontal/vertical spreads.")
    return PERTURBATIONS[tag.kind](value, spread, rng)


def _parse_path(path: str) -> List[Tuple[str, str]]:
    """``"a[k].b"`` -> [("attr", "a"), ("key", "k"), ("attr", "b")]."""
    tokens: List[Tuple[str, str]] = []
    for part in path.split("."):
        name, *keys = part.split("[")
        if name:
            tokens.append(("attr", name))
        tokens.extend(("key", k.rstrip("]")) for k in keys)
    return tokens


def _replace(obj, tokens: List[Tuple[str, str]], change: Callable):
    """A copy of ``obj`` with the value at ``tokens`` replaced by ``change(value)``; obj is not modified."""
    if not tokens:
        return change(obj)
    (kind, name), rest = tokens[0], tokens[1:]
    if kind == "key":
        new = dict(obj)
        new[name] = _replace(obj[name], rest, change)
        return new
    new_child = _replace(getattr(obj, name), rest, change)
    if dataclasses.is_dataclass(obj):
        values = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
        return type(obj)(**{**values, name: new_child})
    return obj.model_copy(update={name: new_child})


def perturbation_size(before: pd.DataFrame, after: pd.DataFrame, kind: UncertaintyKind) -> float:
    """
    The largest change one perturbation made, for the run report: the largest point
    shift (in model units) for point positions, the largest tilt (in degrees) for
    orientations. NaN if the tables cannot be compared row by row.
    """
    if before is None or after is None or len(before) == 0 or len(before) != len(after):
        return float("nan")
    if kind is UncertaintyKind.POINT_POSITIONS:
        a = before[list(POSITION_COLUMNS)].to_numpy(dtype=float)
        b = after[list(POSITION_COLUMNS)].to_numpy(dtype=float)
        return float(np.linalg.norm(b - a, axis=1).max())
    if kind is UncertaintyKind.ORIENTATIONS:
        a = before[list(GRADIENT_COLUMNS)].to_numpy(dtype=float)
        b = after[list(GRADIENT_COLUMNS)].to_numpy(dtype=float)
        cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max())
    return float("nan")


def perturb_tagged_inputs(obj, spreads: Mapping[str, Optional[Spread]], rng: np.random.Generator,
                          sizes: Optional[Dict[str, float]] = None):
    """
    A copy of ``obj`` with its tagged values perturbed.

    Args:
        obj: An instance of a Pydantic model or Pydantic dataclass with tagged fields,
            e.g. Structural Input Data.
        spreads: Spread per path, as :func:`tagged_values` gives it (for a top-level field
            simply its name, e.g. ``"surface_points"``). Paths that are missing or set to
            None stay fixed; tagged fields that are empty in ``obj`` are skipped. Point
            positions take a :class:`PositionSpread` or a number, orientations a number.
        rng: Random number generator.
        sizes: If given, filled with the largest change per perturbed path (see
            :func:`perturbation_size`), for the run report.

    Returns:
        A new object of the same type (validated again, e.g. duplicate points removed).
    """

    def change(value, tag, spread, path):
        new = perturb(value, tag, spread, rng)
        if sizes is not None:
            sizes[path] = perturbation_size(value, new, tag.kind)
        return new

    found = {v.path: v for v in tagged_values(obj)}
    unknown = set(spreads) - set(found)
    if unknown:
        raise ValueError(f"No tagged value {sorted(unknown)} in {type(obj).__name__}; "
                         f"tagged values: {sorted(found)}.")
    result = obj
    for path, spread in spreads.items():
        if spread is None or not found[path].present:
            continue
        tag = found[path].tag
        result = _replace(result, _parse_path(path), lambda value, t=tag, s=spread, p=path: change(value, t, s, p))
    return result


@dataclasses.dataclass(frozen=True)
class Source:
    """
    A place where values enter a composed workflow (design plan 2.3b).

    Attributes:
        kind: Port, setting or output.
        name: The port name, or the component (its title, or a node id in the Workbench).
        argument: The component's argument, for a setting.
    """

    kind: SourceKind
    name: str
    argument: str = ""

    @property
    def key(self) -> str:
        """How the setup and the spreads name this place: a port or component name, or "component.argument"."""
        return f"{self.name}.{self.argument}" if self.kind is SourceKind.SETTING else self.name


class TaggedInputHook:
    """
    The hook an ensemble runner applies where a value enters the composed workflow.

    Pass every value through the hook at the place where it enters, and give the
    component the value the hook returns:

    - ``hook.port(name, value)`` (or ``hook(name, value)``): a port of the workflow, the
      value comes from outside;
    - ``hook.setting(component, argument, value)``: a setting of a component inside the
      workflow (a form value or an unconnected argument);
    - ``hook.output(component, value)``: the output of a component without connected
      inputs inside the workflow, e.g. a loader.

    Never on the connections between components inside the workflow: their values already
    derive from the perturbed ones, and results carry their inputs on, so a value would be
    perturbed a second time. A value that already came out of the hook is refused.

    The hook:

    - records the tagged values that actually enter (``found``), so the uncertainty setup
      can list exactly the tagged values of this workflow: an input that is not connected,
      a component that is not used, or a tagged field that is empty, never shows up;
    - with spreads, returns a perturbed copy. The copy is made once per place, so a value
      that feeds several components gets the same perturbation in all of them.

    Args:
        spreads: Spread per place (``Source.key``) and path, e.g. ``{"Structural Input
            Data": {"surface_points": PositionSpread(vertical=20.0)}}``. None or {} =
            record only (nominal run).
        rng: Random number generator; needed when spreads are given.
    """

    def __init__(self, spreads: Optional[Mapping[str, Mapping[str, Optional[Spread]]]] = None,
                 rng: Optional[np.random.Generator] = None) -> None:
        self.spreads = dict(spreads or {})
        self.rng = rng
        #: Tagged values found per place (``Source.key``), in the order the places were reached.
        self.found: Dict[str, List[TaggedValue]] = {}
        #: The place behind each key.
        self.sources: Dict[str, Source] = {}
        #: Largest change per perturbed value, keyed "place.path" (see perturbation_size).
        self.applied: Dict[str, float] = {}
        self._copies: Dict[str, object] = {}
        self._handed_out: Dict[int, str] = {}  # id of every returned tagged value -> its key (kept alive in _copies)

    def __call__(self, name: str, value):
        """Same as :meth:`port`."""
        return self.port(name, value)

    def port(self, name: str, value):
        """A value entering at a port of the composed workflow."""
        return self._enter(Source(SourceKind.PORT, name), value)

    def setting(self, component: str, argument: str, value):
        """A setting (form value or unconnected argument) of a component inside the workflow."""
        return self._enter(Source(SourceKind.SETTING, component, argument), value)

    def output(self, component: str, value):
        """The output of a component without connected inputs inside the workflow (e.g. a loader)."""
        return self._enter(Source(SourceKind.OUTPUT, component), value)

    def _enter(self, source: Source, value):
        key = source.key
        if key in self.sources:
            if self.sources[key] != source:
                raise ValueError(f"'{key}' names two different places ({self.sources[key].kind.value} and "
                                 f"{source.kind.value}); give them different names.")
            return self._copies[key]
        if id(value) in self._handed_out:
            raise ValueError(f"This value already entered the workflow at '{self._handed_out[id(value)]}'. The "
                             f"hook belongs only where a value enters (a port, a setting, the output of a component "
                             f"without inputs), not on the connections inside the workflow: '{key}' would perturb "
                             f"it a second time.")
        tagged = tagged_values(value)
        self.found[key] = [v for v in tagged if v.present]
        spreads = {p: s for p, s in self.spreads.get(key, {}).items() if s is not None}
        if spreads:
            if self.rng is None:
                raise ValueError("The hook needs a random number generator to perturb inputs.")
            sizes: Dict[str, float] = {}
            value = perturb_tagged_inputs(value, spreads, self.rng, sizes=sizes)
            self.applied.update({f"{key}.{path}": size for path, size in sizes.items()})
        self.sources[key] = source
        self._copies[key] = value
        if tagged:  # only values with tags: plain numbers and enum members are shared objects in Python
            self._handed_out[id(value)] = key
        return value

    def found_table(self) -> List[Tuple[str, TaggedValue]]:
        """(place, tagged value) for every tagged value that entered the workflow."""
        return [(key, v) for key, values in self.found.items() for v in values]

    def found_sources(self) -> List[Tuple[Source, TaggedValue]]:
        """Like :meth:`found_table`, with the full place (kind, component, argument)."""
        return [(self.sources[key], v) for key, values in self.found.items() for v in values]
