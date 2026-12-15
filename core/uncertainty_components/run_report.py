"""
Run report of an ensemble: which realizations failed, where and why.

Failed realizations are expected: random input data can break a model, e.g. a perturbed
fault that leaves too few surface points in a fault block. They are not fixed but left
out of the statistics, and the report makes every failure traceable:

- ``run_realization`` runs one realization and never raises: it returns a
  ``RealizationRecord`` with the seed (to reproduce it), the step that failed, the error
  type and message, a short cause, the full traceback and the largest change the
  perturbation made to each input;
- ``RunReport`` collects the records, groups failures with the same cause (numbers in
  the message are ignored for grouping), compares the perturbation sizes of failed and
  successful realizations, writes the tables and tracebacks to disk and gives a plain
  text summary.

Failures are rarely random: large perturbations fail more often, so the remaining
ensemble is slightly biased towards smaller changes. The summary says how large the
failure share is and warns when it is high.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import time
import traceback as traceback_module
from types import TracebackType
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

logger = logging.getLogger(__name__)

OK = "ok"
FAILED = "failed"

#: Failure share above which the summary warns that the statistics may be biased.
HIGH_FAILURE_SHARE = 0.2

#: Prefix of the columns that hold the largest change per perturbed input.
CHANGE_PREFIX = "largest change: "

_THIS_PACKAGE = "core.uncertainty_components"


# A Pydantic dataclass so that ensembles can store the records (JSON); NaN sizes stay NaN.
@pydantic_dataclass(config=ConfigDict(ser_json_inf_nan="constants"))
class RealizationRecord:
    """
    Outcome of one realization.

    Attributes:
        realization: Index of the realization.
        seed: Seed of its random numbers; running it again with this seed reproduces it.
        status: "ok" or "failed".
        seconds: Run time.
        step: The workflow step (component function) that failed, e.g.
            "compute_structural_model (core.structural_modeling_components.general)".
        error_type: Class name of the error, e.g. "ValueError".
        message: Full error message.
        cause: Short cause: the listed issues of a validation error, else the first line
            of the message.
        raised_at: File and line where the error was raised.
        traceback: Full traceback.
        changes: Largest change per perturbed input ("input name.path" -> value; shift in
            model units for point positions, tilt in degrees for orientations).
    """

    realization: int
    seed: int
    status: str
    seconds: float
    step: str = ""
    error_type: str = ""
    message: str = ""
    cause: str = ""
    raised_at: str = ""
    traceback: str = ""
    changes: Dict[str, float] = dataclasses.field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.status == FAILED

    def row(self) -> Dict[str, Any]:
        """One row of the run table (without the traceback)."""
        row = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
               if f.name not in ("traceback", "changes")}
        row.update({CHANGE_PREFIX + key: value for key, value in self.changes.items()})
        return row


def failing_step(tb: Optional[TracebackType]) -> Tuple[str, str]:
    """
    The workflow step that failed and where the error was raised.

    The step is the outermost frame in ``core`` outside this package, i.e. the component
    function the workflow called (if the error came from the perturbation itself, the
    perturbation function); ``raised_at`` is the innermost frame ("file:line").
    """
    frames = traceback_module.extract_tb(tb)
    step, fallback = "", ""
    current = tb
    while current is not None:
        module = current.tb_frame.f_globals.get("__name__", "")
        name = f"{current.tb_frame.f_code.co_name} ({module})"
        if module.startswith("core.") and not module.startswith(_THIS_PACKAGE):
            step = name
            break
        if not fallback and module.startswith(_THIS_PACKAGE) and module != __name__:
            fallback = name  # e.g. the perturbation itself failed
        current = current.tb_next
    step = step or fallback
    raised_at = f"{os.path.basename(frames[-1].filename)}:{frames[-1].lineno}" if frames else ""
    return step, raised_at


def failure_cause(message: str) -> str:
    """
    Short cause of a failure: the issue lines ("  - ...") of a validation error joined
    with "; ", else the first non-empty line of the message.
    """
    lines = [line.strip() for line in str(message).splitlines()]
    issues = [line[2:].strip() for line in lines if line.startswith("- ")]
    if issues:
        return "; ".join(issues)
    return next((line for line in lines if line), "")


def cause_pattern(cause: str) -> str:
    """The cause with every number replaced by '#', so that similar failures group together."""
    return re.sub(r"\d+(?:\.\d+)?", "#", cause)


def run_realization(realization: int, seed: int, body: Callable[[np.random.Generator], Any],
                    changes: Optional[Callable[[], Dict[str, float]]] = None) -> Tuple[RealizationRecord, Any]:
    """
    Run one realization; never raises.

    Args:
        realization: Index of the realization.
        seed: Its seed; ``body`` gets ``np.random.default_rng(seed)``.
        body: Runs the workflow with this generator and returns the result.
        changes: Called after the run (also after a failure) to get the largest change
            per perturbed input, e.g. ``lambda: hook.applied``.

    Returns:
        The record and the result (None if the realization failed).
    """
    start = time.perf_counter()
    result = None
    try:
        result = body(np.random.default_rng(seed))
        record = RealizationRecord(realization, int(seed), OK, 0.0)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, none is hidden
        step, raised_at = failing_step(error.__traceback__)
        message = str(error)
        record = RealizationRecord(
            realization, int(seed), FAILED, 0.0, step=step, error_type=type(error).__name__,
            message=message, cause=failure_cause(message), raised_at=raised_at,
            traceback="".join(traceback_module.format_exception(type(error), error, error.__traceback__)))
        logger.debug("Realization %d failed in %s: %s", realization, step or "an unknown step", record.cause)
    record.seconds = time.perf_counter() - start
    if changes is not None:
        record.changes = dict(changes())
    return record, result


class RunReport:
    """All realization records of an ensemble, with failure summaries."""

    def __init__(self, records: Optional[List[RealizationRecord]] = None) -> None:
        self.records: List[RealizationRecord] = list(records or [])

    def add(self, record: RealizationRecord) -> None:
        self.records.append(record)

    @property
    def n_total(self) -> int:
        return len(self.records)

    @property
    def n_failed(self) -> int:
        return sum(r.failed for r in self.records)

    @property
    def n_ok(self) -> int:
        return self.n_total - self.n_failed

    @property
    def failure_share(self) -> float:
        return self.n_failed / self.n_total if self.n_total else 0.0

    def table(self) -> pd.DataFrame:
        """One row per realization (everything except the traceback)."""
        return pd.DataFrame([r.row() for r in self.records])

    def failure_summary(self) -> pd.DataFrame:
        """
        Failures grouped by step, error type and cause (numbers ignored), most frequent
        first, with the share of all realizations, an example cause and the realizations.
        """
        columns = ["step", "error_type", "cause", "count", "share", "example", "realizations"]
        failed = [r for r in self.records if r.failed]
        if not failed:
            return pd.DataFrame(columns=columns)
        groups: Dict[Tuple[str, str, str], List[RealizationRecord]] = {}
        for record in failed:
            groups.setdefault((record.step, record.error_type, cause_pattern(record.cause)), []).append(record)
        rows = [{"step": step, "error_type": error_type, "cause": pattern, "count": len(members),
                 "share": len(members) / self.n_total, "example": members[0].cause,
                 "realizations": [m.realization for m in members]}
                for (step, error_type, pattern), members in groups.items()]
        return pd.DataFrame(rows, columns=columns).sort_values("count", ascending=False, ignore_index=True)

    def change_comparison(self) -> pd.DataFrame:
        """
        Mean of the largest change per perturbed input for successful and failed
        realizations: shows whether large perturbations cause the failures.
        """
        table = self.table()
        change_columns = [c for c in table.columns if c.startswith(CHANGE_PREFIX)]
        if not change_columns or table.empty:
            return pd.DataFrame()
        comparison = table.groupby("status")[change_columns].mean().T
        comparison.index = [c[len(CHANGE_PREFIX):] for c in comparison.index]
        return comparison

    def summary_text(self) -> str:
        """Plain text summary for the log or an inspector."""
        lines = [f"{self.n_ok} of {self.n_total} realizations ok, {self.n_failed} failed "
                 f"({self.failure_share:.1%}). Failed realizations are left out of the statistics."]
        if self.failure_share > HIGH_FAILURE_SHARE:
            lines.append(f"Warning: more than {HIGH_FAILURE_SHARE:.0%} failed. Failures usually come from the "
                         "largest perturbations, so the statistics may underestimate the uncertainty; "
                         "consider smaller spreads or more input data.")
        summary = self.failure_summary()
        for _, row in summary.iterrows():
            lines.append(f"- {row['count']} x {row['error_type']} in {row['step'] or 'an unknown step'}: "
                         f"{row['example']}")
            shown = row["realizations"][:10]
            more = " ..." if len(row["realizations"]) > 10 else ""
            lines.append(f"  realizations {', '.join(map(str, shown))}{more}")
        comparison = self.change_comparison()
        if self.n_failed and {OK, FAILED} <= set(comparison.columns):
            lines.append("Mean largest change per input (ok / failed):")
            for name, values in comparison.iterrows():
                lines.append(f"- {name}: {values[OK]:.3g} / {values[FAILED]:.3g}")
        return "\n".join(lines)

    def save(self, directory: str) -> None:
        """
        Write ``run_table.csv`` (one row per realization), ``failure_summary.csv`` and
        ``failure_tracebacks.txt`` (full traceback of every failed realization) to ``directory``.
        """
        os.makedirs(directory, exist_ok=True)
        self.table().to_csv(os.path.join(directory, "run_table.csv"), index=False)
        self.failure_summary().to_csv(os.path.join(directory, "failure_summary.csv"), index=False)
        with open(os.path.join(directory, "failure_tracebacks.txt"), "w", encoding="utf-8") as file:
            for record in self.records:
                if record.failed:
                    file.write(f"=== Realization {record.realization} (seed {record.seed}), "
                               f"step {record.step or 'unknown'} ===\n{record.traceback}\n")
