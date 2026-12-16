"""Plots and report of a Structural Model Ensemble, on both grid types (fixtures in conftest.py)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from core.uncertainty_components import ensemble_visualization as viz  # noqa: E402
from core.uncertainty_components.ensemble_visualization import EnsembleView  # noqa: E402

GRIDS = ["regular", "octree"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# --- unit by name --------------------------------------------------------------------------

def test_the_unit_is_found_by_name_or_id_and_errors_list_the_units(regular):
    ensemble, _ = regular
    i = ensemble.unit_names.index("rock2")
    assert viz.unit_index(ensemble, "rock2") == i
    assert viz.unit_index(ensemble, " ROCK2 ") == i
    assert viz.unit_index(ensemble, str(i)) == i and viz.unit_index(ensemble, i) == i
    for wrong in (None, "", "granite", "99"):
        with pytest.raises(ValueError, match="Units of this model: Basement, "):
            viz.unit_index(ensemble, wrong)


# --- 2D ------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", GRIDS)
@pytest.mark.parametrize("view", list(EnsembleView))
def test_every_2D_view_draws_a_section(kind, view, request):
    ensemble, _ = request.getfixturevalue(kind)
    fig, ax = viz.plot_ensemble_2D(ensemble, view, unit="rock2", axis="y", show=False)
    assert ax.get_images(), "the section is drawn as an image"
    if view is not EnsembleView.NOMINAL:
        assert ax.get_title().startswith("Y slice @ index") and "3 realizations" in ax.get_title()


@pytest.mark.parametrize("kind", GRIDS)
def test_the_section_shows_the_ensembles_values(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    for axis in ("x", "y", "z"):
        cells, index, extent = viz._section_cells(ensemble, axis, None)
        _, ax = viz.plot_ensemble_2D(ensemble, EnsembleView.ENTROPY, axis=axis, show=False,
                                     show_nominal_boundaries=False)
        shown = np.asarray(ax.get_images()[0].get_array())
        assert np.allclose(shown, ensemble.entropy().reshape(-1)[cells].T)
        assert extent[0] == ensemble.grid.extent[[0, 2, 4][[k for k in range(3) if k != "xyz".index(axis)][0]]]


def test_regular_sections_take_the_grid_cells_along_the_axis(regular):
    ensemble, _ = regular
    cells, index, _ = viz._section_cells(ensemble, "x", 7)
    expected = np.take(ensemble.most_likely_unit(), 7, axis=0)
    assert np.array_equal(ensemble.most_likely_unit().reshape(-1)[cells], expected)


def test_section_index_outside_the_grid_is_rejected(regular):
    with pytest.raises(ValueError, match="between 0 and 9"):
        viz.plot_ensemble_2D(regular[0], axis="x", index=10, show=False)


def test_probability_without_a_unit_asks_for_one(octree):
    with pytest.raises(ValueError, match="Enter a unit"):
        viz.plot_ensemble_2D(octree[0], EnsembleView.PROBABILITY, show=False)


@pytest.mark.parametrize("kind", GRIDS)
def test_spaghetti_plot_draws_realizations_medoid_and_nominal(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    _, ax = viz.plot_unit_boundaries_2D(ensemble, axis="y", show=False)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Realizations\\ (3)" in labels[0]
    assert labels[1:] == [f"{s.name} ({s.kind})" for s in ensemble.surfaces] + ["medoid realization", "nominal model"]
    assert not ax.get_images()  # no background by default
    _, ax = viz.plot_unit_boundaries_2D(ensemble, show_most_likely_unit=True, show=False)
    assert ax.get_images()
    _, ax = viz.plot_unit_boundaries_2D(ensemble, axis="z", max_realizations=1, show=False)
    assert "Realizations\\ (1)" in ax.get_legend().get_texts()[0].get_text()


@pytest.mark.parametrize("kind", GRIDS)
def test_convergence_and_volume_plot(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    fig = viz.plot_convergence_and_volumes(ensemble, show=False)
    left, right = fig.axes
    assert left.get_lines()[0].get_xdata().tolist() == [1, 2, 3]
    assert [t.get_text() for t in right.get_xticklabels()] == ensemble.unit_names


# --- 3D ------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", GRIDS)
def test_3D_shows_the_uncertain_cells_and_probability_surfaces(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    cells, name, _ = viz.uncertainty_mesh(ensemble, EnsembleView.ENTROPY, entropy_threshold=0.1)
    assert cells.n_cells == int((ensemble.entropy() >= 0.1).sum()) > 0
    assert cells.cell_data[name].min() >= 0.1
    surfaces, name, title = viz.uncertainty_mesh(ensemble, EnsembleView.PROBABILITY, unit="rock1",
                                                 probability_levels=(0.5,))
    assert surfaces.n_points > 0 and np.allclose(surfaces.point_data[name], 0.5)
    assert "rock1" in title


@pytest.mark.parametrize("kind", GRIDS)
def test_3D_plot_renders(kind, request, tmp_path):
    ensemble, _ = request.getfixturevalue(kind)
    for view in (EnsembleView.ENTROPY, EnsembleView.PROBABILITY):
        plotter = viz.plot_ensemble_3D(ensemble, view, unit="rock1", entropy_threshold=0.1, off_screen=True,
                                       show=False)
        plotter.screenshot(str(tmp_path / f"{view.name}.png"))
        assert (tmp_path / f"{view.name}.png").stat().st_size > 0
        plotter.close()


def test_3D_cell_order_matches_the_regular_grid(regular):
    ensemble, _ = regular
    mesh = viz._cell_mesh(ensemble)
    values = ensemble.entropy()
    mesh.cell_data["h"] = viz._cell_values(ensemble, values)
    centers = mesh.cell_centers().points
    ijk = ensemble.grid.xyz_to_indices(centers)
    assert np.allclose(mesh.cell_data["h"], values[ijk[:, 0], ijk[:, 1], ijk[:, 2]])


def test_3D_only_entropy_and_probability(regular):
    with pytest.raises(ValueError, match="entropy or the probability"):
        viz.plot_ensemble_3D(regular[0], EnsembleView.MOST_LIKELY_UNIT, off_screen=True, show=False)


# --- report --------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", GRIDS)
def test_detailed_report_covers_setup_runs_uncertainty_volumes_and_storage(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    text = viz.detailed_report(ensemble)
    for expected in ("SETUP: 3 realizations requested, master seed 7",
                     "structural_input.surface_points (point_positions; port of the workflow): normal distribution, standard deviation 0 model units "
                     "horizontally (X, Y) and 20 model units vertically (Z), one shift per formation",
                     "structural_input.orientations (orientations; port of the workflow): fixed",
                     "3 of 4 realizations ok, 1 failed",
                     "Mean entropy:", "fewer than 10 realizations", "Medoid realization",
                     "VOLUME PER UNIT", "rock4", "STORAGE: 3 realizations kept"):
        assert expected in text, expected


def test_the_report_says_which_distribution_and_what_the_spread_means():
    from core.uncertainty_components.ensemble_types import EnsembleInput
    from core.uncertainty_components.uncertainty_tags import (Distribution, PositionCorrelation, PositionSpread,
                                                              UncertaintyKind)
    tilt = EnsembleInput(input="s", path="orientations", kind=UncertaintyKind.ORIENTATIONS, spread=14.0,
                         unit="degrees")
    assert tilt.distribution is Distribution.VON_MISES_FISHER  # the default for orientations
    assert viz._spread_text(tilt) == ("von Mises-Fisher distribution: 95 % of the perturbed orientations lie "
                                      "within 14° of the original (concentration kappa = 101)")
    fault = EnsembleInput(input="f", path="fault_surface_points", kind=UncertaintyKind.POINT_POSITIONS,
                          spread=PositionSpread(horizontal=20, vertical=20,
                                                correlation=PositionCorrelation.PER_FORMATION), unit="m")
    assert viz._spread_text(fault) == ("normal distribution, standard deviation 20 m horizontally (X, Y) and "
                                       "20 m vertically (Z), one shift per fault")
    points = EnsembleInput(input="s", path="surface_points", kind=UncertaintyKind.POINT_POSITIONS, spread=5.0)
    assert viz._spread_text(points) == "normal distribution, standard deviation 5 in X, Y and Z, every point on its own"
    assert viz._spread_text(EnsembleInput(input="s", path="orientations", kind=UncertaintyKind.ORIENTATIONS)) == "fixed"
    with pytest.raises(ValueError, match="takes the distribution"):
        EnsembleInput(input="s", path="orientations", kind=UncertaintyKind.ORIENTATIONS,
                      distribution=Distribution.NORMAL)
