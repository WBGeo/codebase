"""
Generic perturbation of tagged inputs.

One function per tag kind (see ``uncertainty_tags.UncertaintyKind``) draws a random
version of an input:

- point positions: normal offsets of X, Y and Z (standard deviation = spread);
- orientations: von Mises-Fisher tilt of the pole vector (G_x, G_y, G_z); the spread
  is the angle within which 95 % of the perturbed poles lie.

``perturb_tagged_inputs`` applies them to all tagged fields of an object, e.g. a
Structural Input Data object, using a spread per field. This is the "hook" an
ensemble runner calls before a component receives its input: the components
themselves know nothing about uncertainty. Inputs are never modified; a perturbed
copy is returned.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, Mapping, Optional

import numpy as np
import pandas as pd
from scipy.stats import vonmises_fisher

from core.uncertainty_components.uncertainty_tags import (
    UncertaintyKind,
    UncertaintyTag,
    tagged_fields,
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


def perturb_tagged_inputs(obj, spreads: Mapping[str, Optional[float]], rng: np.random.Generator):
    """
    A copy of ``obj`` with its tagged fields perturbed.

    Args:
        obj: An instance of a Pydantic model or Pydantic dataclass with tagged fields,
            e.g. Structural Input Data.
        spreads: Spread per field name (see the field's tag for its meaning). Fields that
            are missing or set to None stay fixed.
        rng: Random number generator.

    Returns:
        A new object of the same type (validated again, e.g. duplicate points removed).
    """
    tags = {f.path: f.tag for f in tagged_fields(type(obj))}
    unknown = set(spreads) - set(tags)
    if unknown:
        raise ValueError(f"No tagged field {sorted(unknown)} in {type(obj).__name__}; "
                         f"tagged fields: {sorted(tags)}.")
    changes = {name: perturb(getattr(obj, name), tags[name], spread, rng)
               for name, spread in spreads.items() if spread is not None}
    if dataclasses.is_dataclass(obj):
        values = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
        return type(obj)(**{**values, **changes})
    return obj.model_copy(update=changes)
