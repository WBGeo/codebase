"""
Generic perturbation of tagged inputs.

One function per tag kind (see ``uncertainty_tags.UncertaintyKind``) draws a random
version of an input:

- point positions: normal offsets of X, Y and Z (standard deviation = spread);
- orientations: von Mises-Fisher tilt of the pole vector (G_x, G_y, G_z); the spread
  is the angle within which 95 % of the perturbed poles lie.

``perturb_tagged_inputs`` applies them to the tagged values of an object, e.g. a
Structural Input Data object, using a spread per path. ``TaggedInputHook`` is the
"hook" an ensemble runner applies where an input enters a component: it records which
tagged values actually reach a component (for the uncertainty setup) and returns a
perturbed copy. The components themselves know nothing about uncertainty. Inputs are
never modified.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import vonmises_fisher

from core.uncertainty_components.uncertainty_tags import (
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


def perturb_point_positions(points: pd.DataFrame, sigma: float, rng: np.random.Generator) -> pd.DataFrame:
    """
    Move every point by a normal random offset in X, Y and Z.

    Args:
        points: Table with columns X, Y, Z (other columns are kept unchanged).
        sigma: Standard deviation of the offset per coordinate, in model units.
        rng: Random number generator.

    Returns:
        A perturbed copy of the table.
    """
    if sigma < 0:
        raise ValueError(f"The position spread must not be negative, got {sigma}.")
    result = points.copy()
    xyz = result[list(POSITION_COLUMNS)].to_numpy(dtype=float)
    result[list(POSITION_COLUMNS)] = xyz + rng.normal(0.0, sigma, size=xyz.shape)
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
PERTURBATIONS: Dict[UncertaintyKind, Callable[[pd.DataFrame, float, np.random.Generator], pd.DataFrame]] = {
    UncertaintyKind.POINT_POSITIONS: perturb_point_positions,
    UncertaintyKind.ORIENTATIONS: perturb_orientations,
}


def perturb(value, tag: UncertaintyTag, spread: float, rng: np.random.Generator):
    """Perturb one input according to its tag (None stays None)."""
    if value is None:
        return None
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


def perturb_tagged_inputs(obj, spreads: Mapping[str, Optional[float]], rng: np.random.Generator,
                          sizes: Optional[Dict[str, float]] = None):
    """
    A copy of ``obj`` with its tagged values perturbed.

    Args:
        obj: An instance of a Pydantic model or Pydantic dataclass with tagged fields,
            e.g. Structural Input Data.
        spreads: Spread per path, as :func:`tagged_values` gives it (for a top-level field
            simply its name, e.g. ``"surface_points"``). Paths that are missing or set to
            None stay fixed; tagged fields that are empty in ``obj`` are skipped.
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


class TaggedInputHook:
    """
    The hook an ensemble runner applies where an input enters a component.

    Call it as ``hook(name, value)`` and pass its return value to the component:

    - it records the tagged values that actually reach a component (``found``), so the
      uncertainty setup can list exactly the tagged inputs of this workflow: an input
      that is not connected, or a tagged field that is empty, never shows up;
    - with spreads, it returns a perturbed copy. The copy is made once per input name, so
      an input that feeds several components gets the same perturbation in all of them.

    Args:
        spreads: Spread per input name and path, e.g. ``{"structural_input":
            {"surface_points": 20.0}}``. None or {} = record only (nominal run).
        rng: Random number generator; needed when spreads are given.
    """

    def __init__(self, spreads: Optional[Mapping[str, Mapping[str, Optional[float]]]] = None,
                 rng: Optional[np.random.Generator] = None) -> None:
        self.spreads = dict(spreads or {})
        self.rng = rng
        self.found: Dict[str, List[TaggedValue]] = {}
        #: Largest change per perturbed value, keyed "input name.path" (see perturbation_size).
        self.applied: Dict[str, float] = {}
        self._copies: Dict[str, object] = {}

    def __call__(self, name: str, value):
        if name in self._copies:
            return self._copies[name]
        self.found[name] = [v for v in tagged_values(value) if v.present]
        spreads = {p: s for p, s in self.spreads.get(name, {}).items() if s is not None}
        if spreads:
            if self.rng is None:
                raise ValueError("The hook needs a random number generator to perturb inputs.")
            sizes: Dict[str, float] = {}
            value = perturb_tagged_inputs(value, spreads, self.rng, sizes=sizes)
            self.applied.update({f"{name}.{path}": size for path, size in sizes.items()})
        self._copies[name] = value
        return value

    def found_table(self) -> List[Tuple[str, TaggedValue]]:
        """(input name, tagged value) for every tagged value that reached a component."""
        return [(name, v) for name, values in self.found.items() for v in values]
