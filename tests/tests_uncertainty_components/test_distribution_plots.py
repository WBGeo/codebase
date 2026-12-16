"""Plots of the input distributions of an uncertainty setup (one style per distribution)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from core.uncertainty_components import distribution_plots as dp  # noqa: E402
from core.uncertainty_components import uncertainty_workbench_components as uwc  # noqa: E402
from core.uncertainty_components.ensemble_types import EnsembleInput, EnsembleSetup  # noqa: E402
from core.uncertainty_components.perturbation import kappa_from_angle_95, perturb_orientations  # noqa: E402
from core.uncertainty_components.uncertainty_tags import (  # noqa: E402
    Distribution, PositionCorrelation, PositionSpread, UncertaintyKind)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _points(spread, path="surface_points"):
    return EnsembleInput(input="structural_input", path=path, kind=UncertaintyKind.POINT_POSITIONS,
                         spread=spread, unit="m")


def _orientations(spread, path="orientations"):
    return EnsembleInput(input="structural_input", path=path, kind=UncertaintyKind.ORIENTATIONS, spread=spread)


def _setup(*inputs):
    return EnsembleSetup(inputs=list(inputs), n_realizations=10, master_seed=1)


def test_every_distribution_has_a_plotting_style():
    assert set(dp.DISTRIBUTION_STYLES) == set(Distribution)


# --- von Mises-Fisher angle ----------------------------------------------------------------

@pytest.mark.parametrize("angle_95", [2.0, 14.0, 40.0])
def test_the_angle_density_integrates_to_one_and_puts_95_percent_within_the_angle(angle_95):
    kappa = kappa_from_angle_95(angle_95)
    t = np.linspace(0.0, 180.0, 200001)
    assert np.trapz(dp.vmf_angle_density(t, kappa), t) == pytest.approx(1.0, abs=1e-4)
    assert dp.vmf_angle_cdf(np.array(angle_95), kappa) == pytest.approx(0.95, abs=1e-3)
    inside = t <= angle_95
    assert np.trapz(dp.vmf_angle_density(t[inside], kappa), t[inside]) == pytest.approx(0.95, abs=1e-3)


def test_the_angle_density_matches_the_tilts_the_perturbation_draws():
    """The plot shows the distribution the runs actually use."""
    n, angle_95 = 20000, 14.0
    table = pd.DataFrame({"G_x": np.full(n, 0.3), "G_y": np.full(n, -0.2), "G_z": np.full(n, 0.9)})
    tilted = perturb_orientations(table, angle_95, np.random.default_rng(3))
    a = table.to_numpy() / np.linalg.norm(table.to_numpy(), axis=1)[:, None]
    b = tilted.to_numpy() / np.linalg.norm(tilted.to_numpy(), axis=1)[:, None]
    angles = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0)))
    kappa = kappa_from_angle_95(angle_95)
    for q in (5.0, 10.0, 14.0, 20.0):
        assert np.mean(angles <= q) == pytest.approx(float(dp.vmf_angle_cdf(np.array(q), kappa)), abs=0.01)


def test_the_orientation_row_marks_the_95_percent_angle():
    fig, axes = dp.plot_input_distributions(_setup(_orientations(14.0)), show=False)
    ax = axes[0]
    assert "95 % within 14° (κ = 101)" in [t.get_text() for t in ax.get_legend().get_texts()]
    assert any(np.allclose(line.get_xdata(), 14.0) for line in ax.lines[1:])
    assert ax.get_xlabel().startswith("angle between perturbed and original orientation")


# --- normal ------------------------------------------------------------------------------------

def _labels(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


def test_an_isotropic_spread_is_one_curve():
    for spread in (20.0, PositionSpread(horizontal=20.0, vertical=20.0)):
        _, axes = dp.plot_input_distributions(_setup(_points(spread)), show=False)
        assert _labels(axes[0]) == ["X, Y and Z (each): σ = 20 m"]
        assert "every point on its own" in axes[0].get_legend().get_title().get_text()


def test_horizontal_and_vertical_spreads_are_two_curves_and_a_zero_spread_is_fixed():
    spread = PositionSpread(horizontal=0.0, vertical=20.0, correlation=PositionCorrelation.PER_FORMATION)
    _, axes = dp.plot_input_distributions(_setup(_points(spread)), show=False)
    assert _labels(axes[0]) == ["horizontal: X and Y (each): fixed", "vertical: Z: σ = 20 m"]
    assert "one shift per formation" in axes[0].get_legend().get_title().get_text()
    density = axes[0].lines[1]
    x, y = density.get_xdata(), density.get_ydata()
    assert np.trapz(y, x) == pytest.approx(1.0, abs=1e-3)
    assert x[0] == pytest.approx(-80.0) and x[-1] == pytest.approx(80.0)


def test_fault_points_shifted_together_say_one_shift_per_fault():
    spread = PositionSpread(horizontal=5.0, vertical=5.0, correlation=PositionCorrelation.PER_FORMATION)
    item = EnsembleInput(input="fault_input", path="fault_surface_points", kind=UncertaintyKind.POINT_POSITIONS,
                         spread=spread)
    assert dp.correlation_text(item) == "one shift per fault"


# --- whole figure ------------------------------------------------------------------------------

def _footer(fig):
    return [t.get_text() for t in fig.texts]


def test_one_row_per_varied_input_and_fixed_inputs_listed_below():
    setup = _setup(_points(PositionSpread(horizontal=10.0, vertical=20.0)), _orientations(10.0),
                   _orientations(None, path="fault_orientations"))
    fig, axes = dp.plot_input_distributions(setup, show=False)
    assert len(axes) == 2
    assert [ax.get_title(loc="left") for ax in axes] == ["structural_input.surface_points (point positions)",
                                                         "structural_input.orientations (orientations)"]
    assert _footer(fig) == ["Kept fixed: structural_input.fault_orientations"]


def test_a_setup_without_varied_inputs_says_so():
    fig, axes = dp.plot_input_distributions(_setup(_orientations(None)), show=False)
    assert len(axes) == 1 and not axes[0].axison
    assert axes[0].texts[0].get_text() == "No input is varied: all inputs are kept fixed."


def test_the_inspector_plots_the_ensembles_setup(regular):
    ensemble, _ = regular
    uwc.inspect_structural_model_ensemble_distributions(ensemble, None)
    fig = plt.gcf()
    assert len(fig.axes) == 1
    assert "one shift per formation" in fig.axes[0].get_legend().get_title().get_text()
    assert _footer(fig) == ["Kept fixed: structural_input.orientations"]


def test_a_point_table_with_zero_spreads_plots_as_fixed():
    _, axes = dp.plot_input_distributions(_setup(_points(PositionSpread())), show=False)
    assert _labels(axes[0]) == ["X, Y and Z (each): fixed"]
