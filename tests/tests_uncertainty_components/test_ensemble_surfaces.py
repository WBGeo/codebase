"""Surfaces kept per realization: selection, compact storage, sections (fixtures in conftest.py)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from core.structural_modeling_components.structural_objects.structural_objects import (  # noqa: E402
    FaultMeshType,
    GeoMeshType,
)
from core.uncertainty_components import ensemble_surfaces as es  # noqa: E402
from core.uncertainty_components import ensemble_visualization as viz  # noqa: E402
from core.uncertainty_components.ensemble_types import StructuralModelEnsemble  # noqa: E402
from core.uncertainty_components.run_report import OK, RealizationRecord  # noqa: E402

GRIDS = ["regular", "octree"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("kind", GRIDS)
def test_unit_boundaries_and_faults_are_kept_as_masked_meshes(kind, request):
    ensemble, results = request.getfixturevalue(kind)
    assert [(s.name, s.kind) for s in ensemble.surfaces] == [
        ("rock4", es.UNIT), ("rock3", es.UNIT), ("rock2", es.UNIT), ("rock1", es.UNIT), ("fault", es.FAULT)]
    assert ensemble.has_surfaces() and len(ensemble.member_surfaces) == len(ensemble.members)
    frame = results[0].structural_frame
    decoded = ensemble.member_surface_meshes(0)
    expected = [(e.vertices[GeoMeshType.MASKED], e.edges[GeoMeshType.MASKED])
                for g in frame.structural_groups for e in g.structural_elements]
    fault = frame.fault_frame.fault_elements[0]
    expected.append((fault.vertices[FaultMeshType.MASKED], fault.edges[FaultMeshType.MASKED]))
    for (v, f), mesh in zip(expected, decoded):
        if len(f) == 0:
            assert mesh is None
            continue
        assert np.array_equal(mesh[1], f)
        assert np.allclose(mesh[0], v, atol=1e-3)  # float32 relative to the grid origin


def test_encoding_keeps_precision_of_large_coordinates():
    origin = np.array([5.3e6, 3.2e5, -2000.0])  # real-world (UTM) coordinates
    vertices = origin + np.array([[0.0, 0.0, 0.0], [1234.567, 0.0, 0.0], [0.0, 987.654, 12.345]])
    faces = np.array([[0, 1, 2]])
    mesh = es.decode_surfaces(es.encode_surfaces([None, (vertices, faces)], origin), origin)
    assert mesh[0] is None and np.array_equal(mesh[1][1], faces)
    assert np.abs(mesh[1][0] - vertices).max() < 1e-3


def test_section_of_a_flat_surface_is_a_line_at_its_height():
    # square 0..10 x 0..10 at z = 4, two triangles
    vertices = np.array([[0, 0, 4], [10, 0, 4], [10, 10, 4], [0, 10, 4]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    segments = es.section_segments((vertices, faces), axis=1, coordinate=2.5)  # y section: (x, z)
    assert segments.shape[1:] == (2, 2) and len(segments) == 2
    assert np.allclose(segments[:, :, 1], 4.0)
    xs = np.sort(segments[:, :, 0].ravel())
    assert xs[0] == pytest.approx(0.0) and xs[-1] == pytest.approx(10.0)
    assert len(es.section_segments((vertices, faces), axis=1, coordinate=20.0)) == 0
    assert len(es.section_segments(None, axis=1, coordinate=0.0)) == 0


def test_surfaces_count_against_the_size_limit_and_can_be_switched_off(regular):
    ensemble, results = regular
    without = StructuralModelEnsemble.start(ensemble.run.setup, ensemble.nominal, keep_surfaces=False)
    without.add_realization(RealizationRecord(0, 1, OK, 0.1), results[0])
    assert without.surfaces == [] and without.member_surfaces == [b""] and not without.has_surfaces()
    with_surfaces = StructuralModelEnsemble.start(ensemble.run.setup, ensemble.nominal)
    with_surfaces.add_realization(RealizationRecord(0, 1, OK, 0.1), results[0])
    assert with_surfaces.kept_mb() > without.kept_mb()


def test_realizations_without_meshes_fall_back_to_the_lithology_block(regular, caplog):
    ensemble, results = regular
    fresh = StructuralModelEnsemble.start(ensemble.run.setup, ensemble.nominal)
    fresh.add_lithology(RealizationRecord(0, 1, OK, 0.1), results[0].structural_frame.lith_block)
    assert "without surface meshes" in caplog.text
    assert fresh.member_surfaces == [b""] and not fresh.has_surfaces()
    _, ax = viz.plot_unit_boundaries_2D(fresh, show=False)
    assert "traced from the lithology block" in ax.get_title()


@pytest.mark.parametrize("kind", GRIDS)
def test_spaghetti_plot_draws_the_surface_sections(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    _, ax = viz.plot_unit_boundaries_2D(ensemble, axis="y", show=False)
    assert "traced" not in ax.get_title()
    lines = [c for c in ax.collections if type(c).__name__ == "LineCollection"]
    assert len(lines) == len(ensemble.members) + 2  # realizations, medoid, nominal
    assert all(len(c.get_segments()) for c in lines)
    unit_colors = {s.color for s in ensemble.surfaces}
    assert {tuple(c) for c in lines[0].get_colors()} <= {tuple(matplotlib.colors.to_rgba(u, lines[0].get_alpha()))
                                                          for u in unit_colors}


@pytest.mark.parametrize("kind", GRIDS)
def test_surfaces_survive_the_json_round_trip(kind, request):
    ensemble, _ = request.getfixturevalue(kind)
    copy = StructuralModelEnsemble.model_validate_json(ensemble.model_dump_json())
    assert copy.surfaces == ensemble.surfaces and copy.member_surfaces == ensemble.member_surfaces
    assert copy.has_surfaces()
