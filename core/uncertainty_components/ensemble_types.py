"""
Ensemble result types (design plan 2.6).

An ensemble is the result of an uncertainty analysis: many realizations of a workflow
with perturbed inputs. Each kind of final result has its own type (now: Structural
Model Ensemble; planned: Simulation Ensemble; possible: Mesh Ensemble). Every type has
the same structure:

- a shared part, :class:`EnsembleRunInfo`: the setup, one record per run (status,
  seed, cause of failure, ...), scalars per realization and the convergence history;
- a type-specific part with the statistics.

The ensemble is also the value carried through the loop: each realization is added to
it and its full result is then dropped. Derived quantities (probability, entropy, ...)
are methods, not stored. Ensembles are self-contained and survive a JSON round trip.

Note for the Workbench (stage 4): the ``add_...`` methods change the ensemble in place,
which suits the Python driver. A component must not modify its inputs, so an "Update
Structural Ensemble" component works on a copy (``model_copy`` plus copies of the
arrays and lists; the compressed members are immutable bytes and can be shared).
"""

from __future__ import annotations

import logging
import zlib
from typing import Dict, List, Optional, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
from pydantic_numpy import NpNDArrayInt32

from core.object_components import StructuralModelResults
from core.structural_modeling_components.structural_modeling_visualization.structural_modeling_visualization import (
    BASEMENT_COLOR,
)
from core.structural_modeling_components.structural_objects.grids.grid_classes import (
    ModelGrid,
    OctreeCells,
    OctreeGrid,
    RegularGrid,
    cell_array_shape,
)
from core.uncertainty_components import ensemble_statistics as stats
from core.uncertainty_components import octree_union
from core.uncertainty_components.run_report import FAILED, OK, RealizationRecord, RunReport
from core.uncertainty_components.uncertainty_tags import PositionSpread, UncertaintyKind

logger = logging.getLogger(__name__)

#: Default upper limit for the compressed realizations kept in an ensemble.
DEFAULT_MAX_MEMBER_MB: float = 500.0

#: Prefix of the volume columns in the scalars per realization.
VOLUME_PREFIX = "volume: "


# --- shared part ---------------------------------------------------------------------------

class EnsembleInput(BaseModel):
    """
    One tagged input of the workflow, as listed in the uncertainty setup.

    Attributes:
        input: Name of the input in the workflow, e.g. "structural_input".
        path: Tagged field inside it, e.g. "surface_points".
        kind: What the field holds.
        spread: The spread the user chose, or None if the input was kept fixed.
    """

    model_config = ConfigDict(frozen=True)

    input: str
    path: str
    kind: UncertaintyKind
    spread: Optional[Union[PositionSpread, float]] = None


class EnsembleSetup(BaseModel):
    """
    How the ensemble was made.

    Attributes:
        inputs: Every tagged input that occurs in the workflow, varied or fixed.
        n_realizations: Number of realizations requested.
        master_seed: Seed from which the seed of every realization is derived.
        workflow_steps: Names of the workflow's steps, in order (for the record).
    """

    inputs: List[EnsembleInput] = Field(default_factory=list)
    n_realizations: int = Field(ge=0)
    master_seed: int
    workflow_steps: List[str] = Field(default_factory=list)


class EnsembleRunInfo(BaseModel):
    """
    Shared part of every ensemble type.

    Attributes:
        setup: How the ensemble was made.
        records: One record per run, successful or failed (seed, status, failing step,
            cause, traceback, size of the perturbation, run time).
        scalars: One row per successful realization: its index and the scalars the
            ensemble type collects (e.g. the volume of each unit).
        convergence: One row per successful realization: the number of realizations so
            far and the running values of the type's summary measures.
    """

    model_config = ConfigDict(ser_json_inf_nan="constants")

    setup: EnsembleSetup
    records: List[RealizationRecord] = Field(default_factory=list)
    scalars: List[Dict[str, float]] = Field(default_factory=list)
    convergence: List[Dict[str, float]] = Field(default_factory=list)

    def report(self) -> RunReport:
        """The run report (failure summary, tables, text) of all runs."""
        return RunReport(self.records)

    @property
    def n_ok(self) -> int:
        return sum(r.status == OK for r in self.records)

    @property
    def n_failed(self) -> int:
        return sum(r.status == FAILED for r in self.records)

    def scalars_table(self) -> pd.DataFrame:
        return pd.DataFrame(self.scalars)

    def convergence_table(self) -> pd.DataFrame:
        return pd.DataFrame(self.convergence)


# --- Structural Model Ensemble -------------------------------------------------------------

def _units(result: StructuralModelResults) -> tuple[List[str], List[str]]:
    """Name and colour of each lithology id (0 = basement), as in the structural model plots."""
    names, colors = {0: "Basement"}, {0: BASEMENT_COLOR}
    for group in result.structural_frame.structural_groups:
        for element in group.structural_elements:
            if element.id:
                names[element.id] = element.name
                colors[element.id] = element.color or BASEMENT_COLOR
    n = max(names) + 1
    return [names.get(i, f"unit {i}") for i in range(n)], [colors.get(i, BASEMENT_COLOR) for i in range(n)]


class StructuralModelEnsemble(BaseModel):
    """
    Ensemble of structural models: the result of an uncertainty analysis of a workflow
    that ends with a structural model.

    Per-cell arrays follow the convention of the structural results: on a Regular Grid
    one value per grid cell (shape ``resolution``), on an Octree Grid one value per cell
    of ``cells``. For an Octree Grid, ``cells`` is the union octree of all
    realizations (fine wherever some realization was refined), so the counts are exact.

    Attributes:
        run: Shared part (setup, run records, scalars per realization, convergence).
        unit_names: Name of each lithology id; index = id, 0 = basement.
        unit_colors: Colour of each lithology id (as in the structural model plots).
        grid: The grid of all realizations.
        cells: The union octree (Octree Grid only).
        counts: Number of realizations per cell and unit, shape (n_cells, n_units).
        n_realizations: Number of realizations counted (= successful runs).
        members: Lithology of every kept realization, compressed (zlib; on an Octree
            Grid the leaves in Morton order, see ``octree_union.encode_leaves``).
        member_realizations: Realization index of each kept member.
        max_member_mb: Upper limit for the kept members; beyond it no further members
            are kept (the first ones are a random sample, since realizations are
            independent).
        nominal: The nominal structural model (unperturbed inputs), for reference.
    """

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64", ser_json_inf_nan="constants")

    run: EnsembleRunInfo
    unit_names: List[str]
    unit_colors: List[str]
    grid: ModelGrid
    cells: Optional[OctreeCells] = None
    counts: NpNDArrayInt32
    n_realizations: int = 0
    members: List[bytes] = Field(default_factory=list)
    member_realizations: List[int] = Field(default_factory=list)
    max_member_mb: float = DEFAULT_MAX_MEMBER_MB
    nominal: Optional[StructuralModelResults] = None

    _starts: Optional[npt.NDArray[np.int64]] = PrivateAttr(default=None)
    _member_limit_warned: bool = PrivateAttr(default=False)

    # --- building ----------------------------------------------------------------------------

    @classmethod
    def start(cls, setup: EnsembleSetup, nominal: StructuralModelResults,
              max_member_mb: float = DEFAULT_MAX_MEMBER_MB, keep_nominal: bool = True) -> "StructuralModelEnsemble":
        """
        An empty ensemble for the workflow whose nominal (unperturbed) result is given.

        The grid, unit names and colours are taken from the nominal result.
        """
        frame = nominal.structural_frame
        if frame.grid is None:
            raise ValueError("The nominal structural model has no grid.")
        names, colors = _units(nominal)
        if len(names) > 255:
            raise ValueError("At most 255 units are supported.")
        grid = frame.grid
        if isinstance(grid, OctreeGrid):
            starts = octree_union.base_block_starts(grid)
            cells = octree_union.cells_from_starts(grid, starts)
            n_cells = len(cells)
        else:
            cells, starts = None, None
            n_cells = int(np.prod(grid.resolution))
        ensemble = cls(run=EnsembleRunInfo(setup=setup), unit_names=names, unit_colors=colors, grid=grid,
                       cells=cells, counts=np.zeros((n_cells, len(names)), dtype=np.int32),
                       max_member_mb=max_member_mb, nominal=nominal if keep_nominal else None)
        ensemble._starts = starts
        return ensemble

    def add_failed(self, record: RealizationRecord) -> None:
        """Record a failed run (it is left out of the statistics)."""
        if record.status != FAILED:
            raise ValueError("add_failed takes the record of a failed run.")
        self.run.records.append(record)

    def add_realization(self, record: RealizationRecord, result: StructuralModelResults) -> None:
        """Add a successful realization: counts, compressed member, scalars, convergence."""
        frame = result.structural_frame
        self.add_lithology(record, frame.lith_block, cells=frame.cells, grid=frame.grid)

    def add_lithology(self, record: RealizationRecord, lith_block: npt.ArrayLike,
                      cells: Optional[OctreeCells] = None, grid: Optional[ModelGrid] = None) -> None:
        """
        Add a successful realization from its lithology block alone (and, on an Octree
        Grid, its cells). Lets parallel runs send back only what the ensemble needs
        instead of the whole structural model.
        """
        if record.status != OK:
            raise ValueError("add_realization takes the record of a successful run; use add_failed otherwise.")
        if grid is not None and grid != self.grid:
            raise ValueError("The realization was computed on another grid than the ensemble.")
        lith = np.asarray(lith_block).astype(np.int64).reshape(-1)
        if lith.size and (lith.min() < 0 or lith.max() >= len(self.unit_names)):
            raise ValueError(f"Lithology ids must be in 0..{len(self.unit_names) - 1}, "
                             f"got {lith.min()}..{lith.max()}.")
        if isinstance(self.grid, OctreeGrid):
            member, volumes = self._add_octree(cells, lith)
        else:
            member, volumes = self._add_regular(lith)
        self.n_realizations += 1
        self.run.records.append(record)
        self._keep_member(record.realization, member)
        self.run.scalars.append({"realization": float(record.realization),
                                 **{VOLUME_PREFIX + name: float(v) for name, v in zip(self.unit_names, volumes)}})
        self.run.convergence.append({"n": float(self.n_realizations), "mean_entropy": self.mean_entropy()})

    def _add_regular(self, lith: npt.NDArray[np.int64]) -> tuple[bytes, npt.NDArray[np.float64]]:
        if lith.shape[0] != self.counts.shape[0]:
            raise ValueError(f"Lithology block has {lith.shape[0]} cells, expected {self.counts.shape[0]}.")
        self.counts[np.arange(lith.shape[0]), lith] += 1
        volumes = np.bincount(lith, minlength=len(self.unit_names)) * float(np.prod(self.grid.spacing))
        return zlib.compress(lith.astype(np.uint8).tobytes(), 6), volumes

    def _add_octree(self, cells: Optional[OctreeCells], lith: npt.NDArray[np.int64]) -> tuple[bytes, npt.NDArray[np.float64]]:
        if cells is None or len(cells) != lith.shape[0]:
            raise ValueError("An Octree Grid realization needs its cells, one per lithology value.")
        grid = self.grid
        starts, order = octree_union.sorted_leaves(grid, cells)
        lith_sorted = lith[order]
        union = self._union_starts()
        merged = np.union1d(union, starts)
        counts = octree_union.values_on(merged, union, self.counts)
        counts[np.arange(merged.shape[0]), octree_union.values_on(merged, starts, lith_sorted)] += 1
        self.counts = counts.astype(np.int32)
        self.cells = octree_union.cells_from_starts(grid, merged)
        self._starts = merged
        volumes = np.bincount(lith_sorted, weights=octree_union.volumes_from_starts(grid, starts),
                              minlength=len(self.unit_names))
        return octree_union.encode_leaves(grid, cells, lith), volumes

    def _keep_member(self, realization: int, member: bytes) -> None:
        kept = sum(len(m) for m in self.members)
        if kept + len(member) > self.max_member_mb * 1e6:
            if not self._member_limit_warned:
                logger.warning("The kept realizations reached %.0f MB; further realizations are counted but not "
                               "kept.", self.max_member_mb)
                self._member_limit_warned = True
            return
        self.members.append(member)
        self.member_realizations.append(int(realization))

    def _union_starts(self) -> npt.NDArray[np.int64]:
        if self._starts is None:
            self._starts, _ = octree_union.sorted_leaves(self.grid, self.cells)
        return self._starts

    # --- cells -------------------------------------------------------------------------------

    @property
    def cell_shape(self) -> tuple:
        """Shape of a per-cell array: ``resolution`` (Regular Grid) or ``(len(cells),)``."""
        return cell_array_shape(self.grid, self.cells if isinstance(self.grid, OctreeGrid) else None)

    def cell_volumes(self) -> npt.NDArray[np.float64]:
        """Volume of every cell, shape ``cell_shape``."""
        if isinstance(self.grid, OctreeGrid):
            return octree_union.volumes_from_starts(self.grid, self._union_starts())
        return np.full(self.cell_shape, float(np.prod(self.grid.spacing)))

    def _shaped(self, values: np.ndarray) -> np.ndarray:
        return values.reshape(self.cell_shape + values.shape[1:])

    # --- statistics --------------------------------------------------------------------------

    def probability(self, unit: Optional[int] = None) -> npt.NDArray[np.float64]:
        """Probability of each unit per cell (``cell_shape + (n_units,)``), or of one unit (``cell_shape``)."""
        p = stats.probability(self.counts, self.n_realizations)
        return self._shaped(p if unit is None else p[:, unit])

    def entropy(self, normalized: bool = False) -> npt.NDArray[np.float64]:
        """Information entropy per cell in bits (normalized: divided by log2(n_units))."""
        return self._shaped(stats.entropy(self.counts, self.n_realizations, normalized))

    def cardinality(self) -> npt.NDArray[np.int64]:
        """Number of different units per cell."""
        return self._shaped(stats.cardinality(self.counts))

    def most_likely_unit(self) -> npt.NDArray[np.int64]:
        """Most frequent unit per cell (not itself a valid realization)."""
        return self._shaped(stats.most_likely_unit(self.counts))

    def mean_entropy(self) -> float:
        """Mean entropy over the model in bits, weighted by cell volume."""
        return stats.weighted_mean(stats.entropy(self.counts, self.n_realizations), self.cell_volumes())

    # --- kept realizations -------------------------------------------------------------------

    def member(self, k: int) -> npt.NDArray[np.int64]:
        """Lithology of the k-th kept realization on the ensemble's cells (shape ``cell_shape``)."""
        blob = self.members[k]
        if isinstance(self.grid, OctreeGrid):
            starts, lith = octree_union.decode_leaves(self.grid, blob)
            return octree_union.values_on(self._union_starts(), starts, lith).astype(np.int64)
        return self._shaped(np.frombuffer(zlib.decompress(blob), dtype=np.uint8).astype(np.int64))

    def member_stack(self) -> npt.NDArray[np.int64]:
        """All kept realizations, shape (n_members, n_cells)."""
        return np.stack([self.member(k).reshape(-1) for k in range(len(self.members))])

    def medoid_realization(self) -> int:
        """Realization index of the medoid among the kept realizations (volume-weighted)."""
        k = stats.medoid_index(self.member_stack(), self.cell_volumes().reshape(-1))
        return self.member_realizations[k]

    def summary_text(self) -> str:
        """Plain text summary for logs and inspectors."""
        lines = [f"Structural Model Ensemble: {self.n_realizations} realizations on a "
                 f"{type(self.grid).__name__} ({int(np.prod(self.counts.shape[:1]))} cells), "
                 f"{len(self.unit_names)} units.",
                 f"Mean entropy: {self.mean_entropy():.3f} bits." if self.n_realizations else "No realizations yet.",
                 f"Kept realizations: {len(self.members)} ({sum(len(m) for m in self.members) / 1e6:.1f} MB "
                 "compressed).",
                 self.run.report().summary_text()]
        return "\n".join(lines)
