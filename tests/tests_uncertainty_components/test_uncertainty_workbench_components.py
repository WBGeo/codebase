"""Workbench components of the uncertainty analysis: the ensemble file, loading and the inspectors."""

import matplotlib

matplotlib.use("Agg")

import gzip  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import pyvista as pv  # noqa: E402

from core.uncertainty_components import uncertainty_workbench_components as uwc  # noqa: E402
from core.uncertainty_components.ensemble_types import FILE_EXTENSION, StructuralModelEnsemble  # noqa: E402
from core.uncertainty_components.ensemble_visualization import EnsembleView  # noqa: E402

GRIDS = ["regular", "octree"]


@pytest.fixture(autouse=True)
def _no_windows(monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    yield
    plt.close("all")


def _same(a: StructuralModelEnsemble, b: StructuralModelEnsemble) -> None:
    assert np.array_equal(a.counts, b.counts)
    assert a.members == b.members and a.member_surfaces == b.member_surfaces
    assert a.unit_names == b.unit_names and a.n_realizations == b.n_realizations
    assert len(a.run.records) == len(b.run.records)
    assert (a.nominal is None) == (b.nominal is None)


# --- file -----------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", GRIDS)
def test_saved_ensemble_loads_unchanged(kind, request, tmp_path):
    ensemble, _ = request.getfixturevalue(kind)
    path = ensemble.save(tmp_path / "ensemble")
    assert path.name == "ensemble" + FILE_EXTENSION
    assert path.read_bytes()[:2] == b"\x1f\x8b"  # gzip
    loaded = StructuralModelEnsemble.load(path)
    _same(ensemble, loaded)
    assert np.allclose(loaded.entropy(), ensemble.entropy())


def test_plain_json_loads_too_and_the_extension_is_not_doubled(regular, tmp_path):
    ensemble, _ = regular
    plain = tmp_path / "ensemble.json"
    plain.write_text(ensemble.model_dump_json(), encoding="utf-8")
    _same(ensemble, StructuralModelEnsemble.load(plain))
    assert ensemble.save(tmp_path / ("e" + FILE_EXTENSION)).name == "e" + FILE_EXTENSION
    assert gzip.decompress((tmp_path / ("e" + FILE_EXTENSION)).read_bytes()).startswith(b"{")


@pytest.mark.parametrize("kind", GRIDS)
def test_ensemble_survives_the_workbench_serialization(kind, request):
    # the runner dumps results with exclude_none=True
    ensemble, _ = request.getfixturevalue(kind)
    _same(ensemble, StructuralModelEnsemble.model_validate_json(ensemble.model_dump_json(exclude_none=True)))


# --- load component -------------------------------------------------------------------------

def test_load_component_reads_the_file(regular, tmp_path):
    ensemble, _ = regular
    path = ensemble.save(tmp_path / "ensemble")
    _same(ensemble, uwc.load_structural_model_ensemble(str(path)))


def test_load_component_reports_a_missing_file(tmp_path):
    with pytest.raises(ValueError, match="file not found"):
        uwc.load_structural_model_ensemble(str(tmp_path / ("missing" + FILE_EXTENSION)))


# --- inspectors -----------------------------------------------------------------------------

def test_report_inspector_prints_the_report(regular, capsys):
    uwc.inspect_structural_model_ensemble_report(regular[0], None)
    out = capsys.readouterr().out
    assert "STRUCTURAL MODEL ENSEMBLE" in out and "Units:" in out


@pytest.mark.parametrize("kind", GRIDS)
@pytest.mark.parametrize("view", list(EnsembleView))
def test_2D_inspector_draws_every_view(kind, view, request):
    ensemble, _ = request.getfixturevalue(kind)
    unit = "ROCK1" if view is EnsembleView.PROBABILITY else ""  # case is ignored
    uwc.inspect_structural_model_ensemble_2D(ensemble, None, view=view.value, unit=unit, axis="x", index=None)
    assert plt.get_fignums()


def test_2D_inspector_asks_for_a_unit_and_lists_the_units(regular):
    for unit in ("", "  "):
        with pytest.raises(ValueError, match="Units of this model: .*rock1"):
            uwc.inspect_structural_model_ensemble_2D(regular[0], None, view=EnsembleView.PROBABILITY.value,
                                                     unit=unit)


@pytest.mark.parametrize("kind", GRIDS)
def test_boundaries_inspector_draws_the_realizations(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    uwc.inspect_structural_model_ensemble_boundaries_2D(ensemble, None, axis="y", max_realizations=2,
                                                        show_most_likely_unit=True)
    assert plt.gcf().axes[0].collections


@pytest.mark.parametrize("kind", GRIDS)
@pytest.mark.parametrize("view", [EnsembleView.ENTROPY, EnsembleView.PROBABILITY])
def test_3D_inspector_renders(kind, view, request):
    ensemble, _ = request.getfixturevalue(kind)
    uwc.inspect_structural_model_ensemble_3D(ensemble, None, view=view.value, unit="rock1", entropy_threshold=0.1,
                                             probability_levels="0.2; 0.8")


def test_probability_levels_are_checked():
    assert uwc._levels(" 0.1, 0.5,0.9 ") == [0.1, 0.5, 0.9]
    for text in ("", "0.5, high", "0, 0.5", "1.5"):
        with pytest.raises(ValueError, match="between 0 and 1"):
            uwc._levels(text)


def test_convergence_and_volumes_inspector(octree):
    uwc.inspect_structural_model_ensemble_convergence_volumes(octree[0], None)
    assert len(plt.gcf().axes) >= 2
