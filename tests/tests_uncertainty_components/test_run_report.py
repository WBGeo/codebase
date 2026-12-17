"""Run report of an ensemble: failed realizations are recorded with step, cause and traceback."""

import numpy as np
import pandas as pd
import pytest

from core.object_components import InputData_StructuralElements
from core.structural_modeling_components import general
from core.uncertainty_components.perturbation import (
    TaggedInputHook,
    perturb_orientations,
    perturbation_size,
)
from core.uncertainty_components.run_report import (
    FAILED,
    OK,
    RunReport,
    cause_pattern,
    failure_cause,
    run_realization,
)
from core.uncertainty_components.uncertainty_tags import UncertaintyKind

VALIDATION_MESSAGE = (
    "Input data validation failed - 1 issue(s) detected. Fix these before running the interpolation pipeline:\n"
    "  - Group 'Series1' (domain(s) [0]): Radial Basis Function: the kernel 'thin_plate_spline' needs at "
    "least 4 surface points, but only {n} are available.")


def _validation_failure(n):
    def body(rng):
        raise ValueError(VALIDATION_MESSAGE.format(n=n))
    return body


# --- one realization -----------------------------------------------------------------------

def test_a_successful_realization_returns_its_result_and_seed():
    record, result = run_realization(3, 42, lambda rng: rng.integers(0, 1000))
    assert record.status == OK and not record.failed
    assert record.realization == 3 and record.seed == 42
    assert result == np.random.default_rng(42).integers(0, 1000)  # the seed reproduces it
    assert record.error_type == "" and record.traceback == ""


def test_a_failed_realization_records_the_component_that_failed_and_does_not_raise():
    record, result = run_realization(0, 1, lambda rng: general.compute_structural_model(None))
    assert result is None and record.status == FAILED
    assert record.step == "compute_structural_model (core.structural_modeling_components.general)"
    assert record.error_type == "AttributeError"
    # raised_at is the innermost frame ("file:line"), which may lie in a helper called by the component
    file_name, line = record.raised_at.rsplit(":", 1)
    assert file_name.endswith(".py") and line.isdigit()
    assert file_name in record.traceback
    assert "Traceback" in record.traceback and "compute_structural_model" in record.traceback


def test_a_failing_perturbation_is_named_as_the_step():
    zero = pd.DataFrame({"X": [0.0], "Y": [0.0], "Z": [0.0], "G_x": [0.0], "G_y": [0.0], "G_z": [0.0]})
    record, _ = run_realization(0, 1, lambda rng: perturb_orientations(zero, 10.0, rng))
    assert record.step == "perturb_orientations (core.uncertainty_components.perturbation)"
    assert "zero gradient" in record.cause


def test_the_cause_of_a_validation_error_is_its_issue_list():
    cause = failure_cause(VALIDATION_MESSAGE.format(n=2))
    assert cause.startswith("Group 'Series1' (domain(s) [0]): Radial Basis Function")
    assert "validation failed" not in cause
    assert failure_cause("first line\nsecond line") == "first line"
    assert cause_pattern("only 2 of 4.5 points") == "only # of # points"


# --- perturbation sizes --------------------------------------------------------------------

def test_perturbation_size_is_the_largest_shift_or_tilt():
    before = pd.DataFrame({"X": [0.0, 0.0], "Y": [0.0, 0.0], "Z": [0.0, 0.0],
                           "G_x": [0.0, 0.0], "G_y": [0.0, 0.0], "G_z": [1.0, 1.0]})
    after = before.copy()
    after.loc[1, ["X", "Y", "Z"]] = [3.0, 4.0, 0.0]
    after.loc[0, ["G_x", "G_z"]] = [1.0, 1.0]  # tilted by 45 degrees
    assert perturbation_size(before, after, UncertaintyKind.POINT_POSITIONS) == pytest.approx(5.0)
    assert perturbation_size(before, after, UncertaintyKind.ORIENTATIONS) == pytest.approx(45.0)
    assert np.isnan(perturbation_size(before, after.iloc[:1], UncertaintyKind.POINT_POSITIONS))


def test_the_hook_records_how_much_it_changed_each_input():
    points = pd.DataFrame({"X": [0.0, 10.0, 20.0], "Y": [0.0, 5.0, 0.0], "Z": [1.0, 2.0, 3.0],
                           "formation": ["a", "a", "a"]})
    data = InputData_StructuralElements(name="m", mapping_object={"S": ("a",)}, surface_points=points)
    hook = TaggedInputHook({"structural_input": {"surface_points": 3.0}}, np.random.default_rng(0))
    perturbed = hook("structural_input", data)
    shift = np.linalg.norm(perturbed.surface_points[["X", "Y", "Z"]].to_numpy()
                           - points[["X", "Y", "Z"]].to_numpy(), axis=1).max()
    assert hook.applied == {"structural_input.surface_points": pytest.approx(shift)}


# --- report --------------------------------------------------------------------------------

def _report():
    report = RunReport()
    for i, n in enumerate([1, 2, None, 3, None]):
        body = (lambda rng: "result") if n is None else _validation_failure(n)
        record, _ = run_realization(i, 100 + i, body, changes=lambda i=i: {"structural_input.surface_points": i})
        report.add(record)
    record, _ = run_realization(5, 105, lambda rng: general.compute_structural_model(None))
    report.add(record)
    return report


def test_failures_with_the_same_cause_are_grouped_regardless_of_the_numbers():
    report = _report()
    assert (report.n_total, report.n_ok, report.n_failed) == (6, 2, 4)
    summary = report.failure_summary()
    assert summary["count"].tolist() == [3, 1]
    assert summary.loc[0, "realizations"] == [0, 1, 3]
    assert summary.loc[0, "share"] == pytest.approx(0.5)
    assert "only # are available" in summary.loc[0, "cause"]
    assert summary.loc[1, "error_type"] == "AttributeError"


def test_the_change_comparison_and_the_text_show_ok_versus_failed():
    report = _report()
    comparison = report.change_comparison()
    assert comparison.loc["structural_input.surface_points", OK] == pytest.approx(3.0)  # realizations 2 and 4
    assert comparison.loc["structural_input.surface_points", FAILED] == pytest.approx(4 / 3)  # 0, 1, 3; realization 5 has no change recorded
    text = report.summary_text()
    assert "2 of 6 realizations ok, 4 failed (66.7%)" in text
    assert "Warning: more than 20% failed" in text
    assert "3 x ValueError" in text and "realizations 0, 1, 3" in text
    assert "structural_input.surface_points: 3 / 1.33" in text


def test_no_failures_give_an_empty_summary_and_no_warning():
    report = RunReport()
    report.add(run_realization(0, 1, lambda rng: 1)[0])
    assert report.failure_summary().empty
    assert report.summary_text().startswith("1 of 1 realizations ok, 0 failed")
    assert "Warning" not in report.summary_text()


def test_the_report_is_written_to_disk(tmp_path):
    report = _report()
    report.save(str(tmp_path))
    table = pd.read_csv(tmp_path / "run_table.csv")
    assert len(table) == 6 and "largest change: structural_input.surface_points" in table.columns
    assert "traceback" not in table.columns
    assert len(pd.read_csv(tmp_path / "failure_summary.csv")) == 2
    tracebacks = (tmp_path / "failure_tracebacks.txt").read_text(encoding="utf-8")
    assert tracebacks.count("=== Realization") == 4 and "(seed 105)" in tracebacks
