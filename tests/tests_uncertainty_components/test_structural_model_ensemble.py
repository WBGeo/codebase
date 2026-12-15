"""Structural Model Ensemble: counts, kept realizations and JSON round trip on both grid types."""

import numpy as np
import pytest

from core.structural_modeling_components.structural_objects.grids.grid_classes import (
    OctreeCells,
    OctreeGrid,
    to_regular,
)
from core.uncertainty_components import octree_union
from core.uncertainty_components.ensemble_types import VOLUME_PREFIX, StructuralModelEnsemble
from core.uncertainty_components.run_report import FAILED, OK, RealizationRecord

N = 3  # as in conftest.py


def _brute_counts(ensemble, results):
    """Counts on the finest regular grid, realization by realization."""
    grid = ensemble.grid
    n_units = len(ensemble.unit_names)
    if isinstance(grid, OctreeGrid):
        blocks = [to_regular(grid, r.structural_frame.cells, np.asarray(r.structural_frame.lith_block))
                  for r in results]
    else:
        blocks = [np.asarray(r.structural_frame.lith_block) for r in results]
    flat = np.stack([b.reshape(-1) for b in blocks])
    return np.stack([(flat == u).sum(axis=0) for u in range(n_units)], axis=1)


def _on_finest(ensemble, per_cell):
    """A per-cell array (values or rows) of the ensemble on the finest regular grid, flattened."""
    if isinstance(ensemble.grid, OctreeGrid):
        index = to_regular(ensemble.grid, ensemble.cells, np.arange(len(ensemble.cells))).reshape(-1)
        return np.asarray(per_cell)[index]
    return np.asarray(per_cell).reshape(-1, *np.asarray(per_cell).shape[3:])


# --- counts and statistics -----------------------------------------------------------------

@pytest.mark.parametrize("kind", ["regular", "octree"])
def test_counts_equal_brute_force_counts(kind, request):
    ensemble, results = request.getfixturevalue(kind)
    assert ensemble.n_realizations == N
    assert np.array_equal(_on_finest(ensemble, ensemble.counts.reshape(*ensemble.cell_shape, -1)),
                          _brute_counts(ensemble, results))
    assert (ensemble.counts.sum(axis=1) == N).all()


@pytest.mark.parametrize("kind", ["regular", "octree"])
def test_statistics_have_the_per_cell_shape_of_the_grid(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    shape = (10, 6, 5) if kind == "regular" else (len(ensemble.cells),)
    assert ensemble.cell_shape == shape
    assert ensemble.entropy().shape == shape
    assert ensemble.probability().shape == shape + (len(ensemble.unit_names),)
    assert np.allclose(ensemble.probability().sum(axis=-1), 1.0)
    assert ensemble.cardinality().max() <= N
    assert ensemble.cell_volumes().sum() == pytest.approx(2500 * 1000 * 1000)
    assert ensemble.unit_names[0] == "Basement" and set(ensemble.unit_names[1:]) == {"rock1", "rock2", "rock3",
                                                                                      "rock4"}
    assert len(ensemble.unit_colors) == len(ensemble.unit_names)


def test_octree_mean_entropy_is_volume_weighted(octree):
    ensemble, results = octree
    p = _brute_counts(ensemble, results) / N
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(p > 0, -p * np.log2(p), 0.0).sum(axis=1)
    assert ensemble.mean_entropy() == pytest.approx(h.mean())


# --- run records, scalars, convergence -----------------------------------------------------

@pytest.mark.parametrize("kind", ["regular", "octree"])
def test_failed_runs_are_recorded_but_not_counted(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    assert (ensemble.run.n_ok, ensemble.run.n_failed) == (N, 1)
    assert ensemble.run.report().failure_summary()["count"].tolist() == [1]
    assert "3 of 4 realizations ok, 1 failed" in ensemble.summary_text()


@pytest.mark.parametrize("kind", ["regular", "octree"])
def test_unit_volumes_per_realization_add_up_to_the_model(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    table = ensemble.run.scalars_table()
    assert table["realization"].tolist() == list(range(N))
    volumes = table[[c for c in table.columns if c.startswith(VOLUME_PREFIX)]].sum(axis=1)
    assert volumes.to_numpy() == pytest.approx(2500 * 1000 * 1000)
    assert ensemble.run.convergence_table()["n"].tolist() == [1, 2, 3]


# --- kept realizations ---------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["regular", "octree"])
def test_kept_realizations_decode_to_the_original_lithology(kind, request):
    ensemble, results = request.getfixturevalue(kind)
    assert ensemble.member_realizations == list(range(N))
    for k, result in enumerate(results):
        expected = _brute_counts(ensemble, [result]).argmax(axis=1)
        assert np.array_equal(_on_finest(ensemble, ensemble.member(k)), expected)
    assert ensemble.medoid_realization() in range(N)


def test_beyond_the_size_limit_realizations_are_counted_but_not_kept(regular):
    nominal = regular[0].nominal
    ensemble = StructuralModelEnsemble.start(regular[0].run.setup, nominal, max_member_mb=0.0, keep_nominal=False)
    ensemble.add_realization(RealizationRecord(realization=0, seed=1, status=OK, seconds=0.1), nominal)
    assert ensemble.n_realizations == 1 and ensemble.members == [] and ensemble.nominal is None


def test_wrong_inputs_are_rejected(regular, octree):
    ensemble, results = regular
    with pytest.raises(ValueError, match="another grid"):
        ensemble.model_copy(deep=True).add_realization(RealizationRecord(9, 1, OK, 0.1), octree[1][0])
    with pytest.raises(ValueError, match="failed run"):
        ensemble.model_copy(deep=True).add_failed(RealizationRecord(9, 1, OK, 0.1))
    with pytest.raises(ValueError, match="successful run"):
        ensemble.model_copy(deep=True).add_realization(RealizationRecord(9, 1, FAILED, 0.1), results[0])


# --- JSON round trip -----------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["regular", "octree"])
def test_the_ensemble_survives_a_json_round_trip_and_can_be_continued(kind, request):
    ensemble, results = request.getfixturevalue(kind)
    copy = StructuralModelEnsemble.model_validate_json(ensemble.model_dump_json())
    assert type(copy.grid) is type(ensemble.grid)
    assert np.array_equal(copy.counts, ensemble.counts)
    assert copy.members == ensemble.members and copy.unit_names == ensemble.unit_names
    assert copy.run.records == ensemble.run.records
    assert copy.mean_entropy() == pytest.approx(ensemble.mean_entropy())
    assert np.array_equal(copy.member(0), ensemble.member(0))
    assert copy.nominal is not None
    # continue after the round trip: the union octree is rebuilt from the stored cells
    copy.add_realization(RealizationRecord(N + 1, 1, OK, 0.1), results[0])
    assert copy.n_realizations == N + 1 and (copy.counts.sum(axis=1) == N + 1).all()


# --- octree helpers ------------------------------------------------------------------------

def test_octree_leaves_round_trip_through_intervals_and_compact_encoding(octree):
    ensemble, results = octree
    frame = results[0].structural_frame
    grid, cells, lith = ensemble.grid, frame.cells, np.asarray(frame.lith_block)
    starts, order = octree_union.sorted_leaves(grid, cells)
    rebuilt = octree_union.cells_from_starts(grid, starts)
    assert np.array_equal(rebuilt.level, cells.level[order]) and np.array_equal(rebuilt.ijk, cells.ijk[order])
    decoded_starts, decoded = octree_union.decode_leaves(grid, octree_union.encode_leaves(grid, cells, lith))
    assert np.array_equal(decoded_starts, starts) and np.array_equal(decoded, lith[order])


def test_cells_that_do_not_tile_the_grid_are_rejected():
    grid = OctreeGrid(extent=(0, 1, 0, 1, 0, 1), base_resolution=(1, 1, 1), max_level=1)
    half = OctreeCells(level=np.array([1, 1], dtype=np.uint8), ijk=np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32))
    with pytest.raises(ValueError, match="tile"):
        octree_union.sorted_leaves(grid, half)


# --- easy access for follow-up work --------------------------------------------------------

MODEL_VOLUME = 2500 * 1000 * 1000


@pytest.mark.parametrize("kind", ["regular", "octree"])
def test_unit_volumes_per_realization_and_their_summary(kind, request):
    ensemble, results = request.getfixturevalue(kind)
    volumes = ensemble.unit_volumes()
    assert list(volumes.columns) == ensemble.unit_names and list(volumes.index) == list(range(N))
    assert volumes.sum(axis=1).to_numpy() == pytest.approx(MODEL_VOLUME)
    summary = ensemble.volume_summary()
    assert list(summary.index) == ensemble.unit_names
    assert list(summary.columns) == ["mean", "std", "P10", "P50", "P90", "nominal"]
    assert summary["mean"].sum() == pytest.approx(MODEL_VOLUME) and summary["nominal"].sum() == pytest.approx(MODEL_VOLUME)
    assert (summary["P10"] <= summary["P50"]).all() and (summary["P50"] <= summary["P90"]).all()
    assert summary.loc["rock2", "mean"] == pytest.approx(volumes["rock2"].mean())


def test_volume_summary_without_nominal_model(regular):
    ensemble, results = regular
    lean = StructuralModelEnsemble.start(ensemble.run.setup, ensemble.nominal, keep_nominal=False)
    lean.add_realization(RealizationRecord(0, 1, OK, 0.1), results[0])
    assert lean.nominal_volumes() is None and lean.volume_summary()["nominal"].isna().all()


@pytest.mark.parametrize("kind", ["regular", "octree"])
def test_cell_table_has_one_row_per_cell_with_coordinates_and_statistics(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    table = ensemble.cell_table()
    assert len(table) == ensemble.counts.shape[0]
    assert table["volume"].sum() == pytest.approx(MODEL_VOLUME)
    probabilities = table[[f"probability: {name}" for name in ensemble.unit_names]]
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.allclose(table["entropy"], ensemble.entropy().reshape(-1))
    assert set(table["most likely unit"]) <= set(ensemble.unit_names)
    # every cell center lies inside the model
    for axis, (lo, hi) in zip("XYZ", [(0, 2500), (0, 1000), (0, 1000)]):
        assert table[axis].between(lo, hi).all()


def test_units_can_be_named_and_realizations_looked_up_by_index(regular):
    ensemble, _ = regular
    i = ensemble.unit_names.index("rock2")
    assert np.array_equal(ensemble.probability("rock2"), ensemble.probability(i))
    with pytest.raises(ValueError, match="Units of this model"):
        ensemble.probability("granite")
    assert np.array_equal(ensemble.realization_lithology(2), ensemble.member(2))
    with pytest.raises(ValueError, match="not kept"):
        ensemble.realization_lithology(N)  # the failed run
    assert len(ensemble.run.run_table()) == N + 1
    assert ensemble.run.failure_summary()["count"].tolist() == [1]
