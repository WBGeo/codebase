"""Perturbation of tagged inputs and ensemble statistics (stage 1 backend functions)."""

import numpy as np
import pandas as pd
import pytest

from core.object_components import InputData_FaultElements, InputData_StructuralElements
from core.uncertainty_components.ensemble_statistics import StructuralEnsembleAccumulator
from core.uncertainty_components.perturbation import (
    kappa_from_angle_95,
    perturb_orientations,
    perturb_point_positions,
    perturb_tagged_inputs,
)


def _points(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"X": rng.uniform(0, 100, n), "Y": rng.uniform(0, 50, n), "Z": rng.uniform(0, 30, n),
                         "formation": ["a"] * (n // 2) + ["b"] * (n - n // 2)})


def _orientations(gradients):
    g = np.asarray(gradients, dtype=float)
    return pd.DataFrame({"X": 1.0, "Y": 2.0, "Z": 3.0, "G_x": g[:, 0], "G_y": g[:, 1], "G_z": g[:, 2],
                         "formation": "a"})


# --- point positions -----------------------------------------------------------------------

def test_point_positions_get_normal_offsets_with_the_given_sigma():
    points = _points(4000)
    moved = perturb_point_positions(points, 5.0, np.random.default_rng(1))
    offsets = (moved[["X", "Y", "Z"]] - points[["X", "Y", "Z"]]).to_numpy()
    assert offsets.std(axis=0) == pytest.approx([5.0, 5.0, 5.0], rel=0.05)
    assert np.abs(offsets.mean(axis=0)).max() < 0.3
    assert moved["formation"].tolist() == points["formation"].tolist()
    assert points.equals(_points(4000))  # input unchanged


def test_same_seed_gives_the_same_perturbation():
    a = perturb_point_positions(_points(), 2.0, np.random.default_rng(7))
    b = perturb_point_positions(_points(), 2.0, np.random.default_rng(7))
    assert a.equals(b)


# --- orientations --------------------------------------------------------------------------

def test_kappa_of_14_degrees_is_about_100():
    assert kappa_from_angle_95(14.0) == pytest.approx(100.0, rel=0.02)
    with pytest.raises(ValueError):
        kappa_from_angle_95(0.0)


@pytest.mark.parametrize("pole", [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.3, -0.5, 0.8]])
def test_orientations_tilt_around_their_own_pole_with_95_percent_within_the_angle(pole):
    """Holds for horizontal, overturned, vertical and oblique planes alike (no dip/azimuth distortion)."""
    n = 4000
    unit_pole = np.asarray(pole) / np.linalg.norm(pole)
    gradients = np.tile(unit_pole * 2.5, (n, 1))  # length 2.5 must be kept
    tilted = perturb_orientations(_orientations(gradients), 14.0, np.random.default_rng(3))
    g = tilted[["G_x", "G_y", "G_z"]].to_numpy()
    assert np.linalg.norm(g, axis=1) == pytest.approx(2.5)
    angles = np.degrees(np.arccos(np.clip(g @ unit_pole / 2.5, -1, 1)))
    assert np.percentile(angles, 95) == pytest.approx(14.0, abs=0.5)
    # mean direction stays the pole
    assert (g.mean(axis=0) / np.linalg.norm(g.mean(axis=0))) @ unit_pole > 0.999


# --- the hook on real input data objects -------------------------------------------------

def test_tagged_inputs_are_perturbed_and_fixed_ones_kept():
    points = _points(20)
    orientations = _orientations([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
    data = InputData_StructuralElements("m", {"g": ("a", "b")}, points, orientations)
    perturbed = perturb_tagged_inputs(data, {"surface_points": 3.0, "orientations": None},
                                      np.random.default_rng(0))
    assert type(perturbed) is InputData_StructuralElements and perturbed is not data
    assert not np.allclose(perturbed.surface_points[["X", "Y", "Z"]], data.surface_points[["X", "Y", "Z"]])
    assert perturbed.orientations.equals(data.orientations)  # fixed
    assert perturbed.mapping_object == data.mapping_object
    assert data.surface_points.equals(InputData_StructuralElements("m", {"g": ("a", "b")}, _points(20),
                                                                   orientations).surface_points)


def test_fault_input_data_is_perturbed_the_same_way():
    points = pd.DataFrame({"X": [0.0, 10.0, 10.0], "Y": [0.0, 0.0, 10.0], "Z": [0.0, 5.0, 5.0],
                           "formation": "F1"})
    data = InputData_FaultElements("faults", points, _orientations([[1.0, 0.0, 0.0]]).assign(formation="F1"),
                                   ["F1"])
    perturbed = perturb_tagged_inputs(data, {"fault_orientations": 10.0}, np.random.default_rng(0))
    assert perturbed.fault_surface_points.equals(data.fault_surface_points)
    assert not np.allclose(perturbed.fault_orientations[["G_x", "G_y", "G_z"]],
                           data.fault_orientations[["G_x", "G_y", "G_z"]])
    assert perturbed.fault_names == ["F1"]


def test_unknown_fields_are_rejected():
    data = InputData_StructuralElements("m", {"g": ("a", "b")}, _points(20))
    with pytest.raises(ValueError, match="No tagged field"):
        perturb_tagged_inputs(data, {"name": 1.0}, np.random.default_rng(0))
    # a missing optional input stays missing
    assert perturb_tagged_inputs(data, {"orientations": 14.0}, np.random.default_rng(0)).orientations is None


# --- ensemble statistics -------------------------------------------------------------------

def test_probability_entropy_and_cardinality():
    acc = StructuralEnsembleAccumulator(["basement", "a", "b"], grid_shape=(2, 1, 1))
    acc.update(np.array([[[0]], [[1]]]))
    acc.update(np.array([[[0]], [[2]]]))
    assert acc.n_realizations == 2
    assert acc.probability(1).ravel().tolist() == [0.0, 0.5]
    assert acc.probability().shape == (2, 1, 1, 3)
    assert acc.entropy().ravel().tolist() == pytest.approx([0.0, 1.0])  # two equally likely units: 1 bit
    assert acc.entropy(normalized=True).ravel()[1] == pytest.approx(1.0 / np.log2(3))
    assert acc.cardinality().ravel().tolist() == [1, 2]
    assert acc.most_likely_unit().ravel()[0] == 0
    assert acc.mean_entropy() == pytest.approx(0.5)
    assert acc.mean_entropy(cell_volumes=[3.0, 1.0]) == pytest.approx(0.25)


def test_asymmetric_grid_and_octree_shaped_blocks():
    acc = StructuralEnsembleAccumulator(["basement", "a"], grid_shape=(5, 4, 3))
    block = np.zeros((5, 4, 3), dtype=int)
    block[4, 3, 2] = 1
    acc.update(block)
    assert acc.probability(1)[4, 3, 2] == 1.0 and acc.probability(1).sum() == 1.0
    octree = StructuralEnsembleAccumulator(["basement", "a"], grid_shape=(7,))
    octree.update(np.array([0, 1, 1, 0, 0, 0, 1]))
    assert octree.entropy().shape == (7,)
    with pytest.raises(ValueError, match="shape"):
        acc.update(np.zeros((3, 4, 5), dtype=int))
    with pytest.raises(ValueError, match="ids"):
        octree.update(np.array([0, 1, 2, 0, 0, 0, 0]))


def test_medoid_is_a_real_realization_in_the_middle_of_the_ensemble():
    acc = StructuralEnsembleAccumulator(["basement", "a"], grid_shape=(10,), keep_realizations=True)
    for k in (2, 5, 4, 6, 9):  # number of cells of unit "a" from the left
        acc.update(np.r_[np.ones(k, int), np.zeros(10 - k, int)])
    assert acc.medoid_index() == 1  # k = 5, the median boundary position
    assert acc.realizations().shape == (5, 10)
    with pytest.raises(ValueError, match="not kept"):
        StructuralEnsembleAccumulator(["basement"], grid_shape=(1,)).realizations()
    with pytest.raises(ValueError, match="no realizations"):
        StructuralEnsembleAccumulator(["basement"], grid_shape=(1,)).entropy()
