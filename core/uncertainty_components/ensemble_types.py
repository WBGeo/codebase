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

import gzip
import logging
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator
from py_api_wbgeo.nodesapi import wbgeo_type
from pydantic_numpy import NpNDArrayInt32

from core import workbench_palette as palette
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
    cell_centers,
)
from core.uncertainty_components import ensemble_statistics as stats
from core.uncertainty_components import ensemble_surfaces, octree_union
from core.uncertainty_components.ensemble_surfaces import EnsembleSurface, Mesh
from core.uncertainty_components.run_report import FAILED, OK, RealizationRecord, RunReport
from core.uncertainty_components.uncertainty_tags import (
    DISTRIBUTIONS_OF_KIND,
    Distribution,
    PositionSpread,
    SourceKind,
    UncertaintyKind,
)

logger = logging.getLogger(__name__)

#: File extension of a saved Structural Model Ensemble (gzip-compressed JSON).
FILE_EXTENSION = ".wbgeo_sme"

#: Default upper limit for the compressed realizations kept in an ensemble.
DEFAULT_MAX_MEMBER_MB: float = 500.0

#: Prefix of the volume columns in the scalars per realization.
VOLUME_PREFIX = "volume: "


# --- shared part ---------------------------------------------------------------------------

class EnsembleInput(BaseModel):
    """
    One tagged input of the workflow, as listed in the uncertainty setup.

    Attributes:
        input: Where the tagged value enters the workflow, as the hook names it (``Source.key``):
            a port name (e.g. "structural_input"), a component and argument for a setting
            (e.g. "Compute Structural Model.options"), or a component for the output of a
            component without inputs (e.g. "Structural Input Data").
        path: Tagged field inside it, e.g. "surface_points".
        kind: What the field holds.
        spread: The spread the user chose, or None if the input was kept fixed. Its meaning
            follows from the distribution: the standard deviation (normal distribution;
            horizontal and vertical for a ``PositionSpread``), or the angle within which
            95 % of the perturbed orientations lie (von Mises-Fisher).
        distribution: Distribution of the perturbation (default: the first allowed one
            for the kind, see ``DISTRIBUTIONS_OF_KIND``).
        unit: Unit of the spread, from the input's tag (e.g. "model units", "degrees").
        source: Which kind of place ``input`` names (port, setting or output; ensembles
            saved before 2026-12-16 only had ports).
    """

    model_config = ConfigDict(frozen=True)

    input: str
    path: str
    kind: UncertaintyKind
    spread: Optional[Union[PositionSpread, float]] = None
    distribution: Optional[Distribution] = None
    unit: str = ""
    source: SourceKind = SourceKind.PORT

    @model_validator(mode="after")
    def _distribution_follows_kind(self) -> "EnsembleInput":
        allowed = DISTRIBUTIONS_OF_KIND[self.kind]
        if self.distribution is None:
            object.__setattr__(self, "distribution", allowed[0])
        elif self.distribution not in allowed:
            raise ValueError(f"A {self.kind.value} input takes the distribution(s) "
                             f"{', '.join(d.value for d in allowed)}.")
        return self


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

    def run_table(self) -> pd.DataFrame:
        """One row per run, successful or failed: seed, status, run time, failing step, cause, ..."""
        return self.report().table()

    def failure_summary(self) -> pd.DataFrame:
        """The failed runs grouped by cause, with their number and realization indices."""
        return self.report().failure_summary()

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


@wbgeo_type(name="Structural Model Ensemble", color=palette.UNCERTAINTY,
            identifier="wbgeo::structural_model_ensemble")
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
        surfaces: The surfaces kept per realization (unit boundaries and faults; see
            ``ensemble_surfaces``), in the order of every entry of ``member_surfaces``.
        member_surfaces: The surfaces of every kept realization, compressed; empty bytes
            where a realization was computed without surface meshes.
        keep_surfaces: Whether surfaces are kept (they make smooth boundary lines in the
            plots, at roughly 50-250 KB per realization).
        max_member_mb: Upper limit for the kept members (lithology and surfaces); beyond it no further members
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
    surfaces: List[EnsembleSurface] = Field(default_factory=list)
    member_surfaces: List[bytes] = Field(default_factory=list)
    keep_surfaces: bool = True
    max_member_mb: float = DEFAULT_MAX_MEMBER_MB
    nominal: Optional[StructuralModelResults] = None

    _starts: Optional[npt.NDArray[np.int64]] = PrivateAttr(default=None)
    _member_limit_warned: bool = PrivateAttr(default=False)
    _no_surfaces_warned: bool = PrivateAttr(default=False)

    # --- building ----------------------------------------------------------------------------

    @classmethod
    def start(cls, setup: EnsembleSetup, nominal: StructuralModelResults,
              max_member_mb: float = DEFAULT_MAX_MEMBER_MB, keep_nominal: bool = True,
              keep_surfaces: bool = True) -> "StructuralModelEnsemble":
        """
        An empty ensemble for the workflow whose nominal (unperturbed) result is given.

        The grid, unit names and colours and the list of surfaces are taken from the
        nominal result. Surfaces are only kept if the realizations are computed with
        surface meshes.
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
                       max_member_mb=max_member_mb, nominal=nominal if keep_nominal else None,
                       surfaces=ensemble_surfaces.surface_list(nominal) if keep_surfaces else [],
                       keep_surfaces=keep_surfaces)
        ensemble._starts = starts
        return ensemble

    def add_failed(self, record: RealizationRecord) -> None:
        """Record a failed run (it is left out of the statistics)."""
        if record.status != FAILED:
            raise ValueError("add_failed takes the record of a failed run.")
        self.run.records.append(record)

    def add_realization(self, record: RealizationRecord, result: StructuralModelResults) -> None:
        """Add a successful realization: counts, compressed member and surfaces, scalars, convergence."""
        frame = result.structural_frame
        meshes = ensemble_surfaces.surface_meshes(result, self.surfaces) if self.keep_surfaces else None
        self.add_lithology(record, frame.lith_block, cells=frame.cells, grid=frame.grid, surface_meshes=meshes)

    def add_lithology(self, record: RealizationRecord, lith_block: npt.ArrayLike,
                      cells: Optional[OctreeCells] = None, grid: Optional[ModelGrid] = None,
                      surface_meshes: Optional[Sequence[Optional[Mesh]]] = None) -> None:
        """
        Add a successful realization from its lithology block (and, on an Octree Grid,
        its cells) and optionally its surfaces (``ensemble_surfaces.surface_meshes``, in
        the order of ``surfaces``). Lets parallel runs send back only what the ensemble
        needs instead of the whole structural model.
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
        self._keep_member(record.realization, member, self._encode_surfaces(surface_meshes))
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

    def _encode_surfaces(self, meshes: Optional[Sequence[Optional[Mesh]]]) -> bytes:
        if not self.keep_surfaces:
            return b""
        if meshes is None or not ensemble_surfaces.has_any_mesh(meshes):
            if not self._no_surfaces_warned:
                logger.warning("A realization was computed without surface meshes: its boundaries are drawn from the "
                               "lithology block (compute the structural model with surface meshes for smooth lines).")
                self._no_surfaces_warned = True
            return b""
        if len(meshes) != len(self.surfaces):
            raise ValueError(f"{len(meshes)} surface meshes for {len(self.surfaces)} surfaces.")
        return ensemble_surfaces.encode_surfaces(meshes, self._origin())

    def _origin(self) -> np.ndarray:
        return np.array(self.grid.extent[0::2], dtype=np.float64)

    def kept_mb(self) -> float:
        """Size of the kept realizations (lithology and surfaces, compressed) in MB."""
        return (sum(len(m) for m in self.members) + sum(len(m) for m in self.member_surfaces)) / 1e6

    def _keep_member(self, realization: int, member: bytes, surfaces: bytes) -> None:
        if (self.kept_mb() * 1e6 + len(member) + len(surfaces)) > self.max_member_mb * 1e6:
            if not self._member_limit_warned:
                logger.warning("The kept realizations reached %.0f MB; further realizations are counted but not "
                               "kept.", self.max_member_mb)
                self._member_limit_warned = True
            return
        self.members.append(member)
        self.member_surfaces.append(surfaces)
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

    def cell_centers(self) -> npt.NDArray[np.float64]:
        """Center of every cell, shape (n_cells, 3), in the order of a flattened per-cell array."""
        return cell_centers(self.grid, self.cells if isinstance(self.grid, OctreeGrid) else None)

    def _shaped(self, values: np.ndarray) -> np.ndarray:
        return values.reshape(self.cell_shape + values.shape[1:])

    # --- units ---------------------------------------------------------------------------

    def unit_id(self, unit: Union[str, int]) -> int:
        """
        Lithology id of a unit given by name (case ignored) or id.

        Raises:
            ValueError: If the unit is missing or unknown; the message lists the units.
        """
        names = self.unit_names
        available = ", ".join(names)
        if unit is None or (isinstance(unit, str) and not unit.strip()):
            raise ValueError(f"Enter a unit. Units of this model: {available}.")
        if isinstance(unit, (int, np.integer)) or (isinstance(unit, str) and unit.strip().isdigit()):
            if 0 <= int(unit) < len(names):
                return int(unit)
        else:
            lowered = [n.lower() for n in names]
            if unit.strip().lower() in lowered:
                return lowered.index(unit.strip().lower())
        raise ValueError(f"Unknown unit '{unit}'. Units of this model: {available}.")

    # --- statistics --------------------------------------------------------------------------

    def probability(self, unit: Optional[Union[str, int]] = None) -> npt.NDArray[np.float64]:
        """
        Probability of each unit per cell (``cell_shape + (n_units,)``), or of one unit given
        by name or id (``cell_shape``).
        """
        p = stats.probability(self.counts, self.n_realizations)
        return self._shaped(p if unit is None else p[:, self.unit_id(unit)])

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

    def cell_table(self) -> pd.DataFrame:
        """
        All per-cell statistics as one table, one row per cell (for export and follow-up
        work): X, Y, Z of the cell center, cell volume, entropy (bits), number of units,
        most likely unit (name), and the probability of every unit ("probability: <unit>").
        """
        centers = self.cell_centers()
        table = pd.DataFrame({"X": centers[:, 0], "Y": centers[:, 1], "Z": centers[:, 2],
                              "volume": self.cell_volumes().reshape(-1),
                              "entropy": self.entropy().reshape(-1),
                              "number of units": self.cardinality().reshape(-1),
                              "most likely unit": np.array(self.unit_names)[self.most_likely_unit().reshape(-1)]})
        p = self.probability().reshape(-1, len(self.unit_names))
        for i, name in enumerate(self.unit_names):
            table[f"probability: {name}"] = p[:, i]
        return table

    # --- volumes -----------------------------------------------------------------------------

    def unit_volumes(self) -> pd.DataFrame:
        """Volume of every unit (columns) in every successful realization (rows, indexed by realization)."""
        table = self.run.scalars_table()
        if table.empty:
            return pd.DataFrame(columns=self.unit_names, index=pd.Index([], name="realization"))
        volumes = table.set_index(table["realization"].astype(int).rename("realization"))
        return volumes[[VOLUME_PREFIX + name for name in self.unit_names]].set_axis(self.unit_names, axis=1)

    def nominal_volumes(self) -> Optional[pd.Series]:
        """Volume of every unit in the nominal model, or None if it was not kept."""
        if self.nominal is None:
            return None
        frame = self.nominal.structural_frame
        lith = np.asarray(frame.lith_block).astype(np.int64).reshape(-1)
        if isinstance(frame.grid, OctreeGrid):
            weights = np.prod(frame.grid.cell_size(frame.cells.level), axis=1)
        else:
            weights = np.full(lith.shape, float(np.prod(frame.grid.spacing)))
        return pd.Series(np.bincount(lith, weights=weights, minlength=len(self.unit_names)), index=self.unit_names,
                         name="nominal")

    def volume_summary(self) -> pd.DataFrame:
        """
        Volume of every unit over the realizations: mean, standard deviation, P10, P50, P90
        and the nominal model's volume (NaN if it was not kept). One row per unit.
        """
        volumes = self.unit_volumes()
        summary = pd.DataFrame({"mean": volumes.mean(), "std": volumes.std(ddof=0),
                                "P10": volumes.quantile(0.1), "P50": volumes.quantile(0.5),
                                "P90": volumes.quantile(0.9)}, index=self.unit_names)
        nominal = self.nominal_volumes()
        summary["nominal"] = np.nan if nominal is None else nominal
        return summary.rename_axis("unit")

    # --- kept realizations -------------------------------------------------------------------

    def realization_lithology(self, realization: int) -> npt.NDArray[np.int64]:
        """
        Lithology of a kept realization, by its realization index (as in the run table),
        on the ensemble's cells (shape ``cell_shape``).
        """
        if realization not in self.member_realizations:
            raise ValueError(f"Realization {realization} is not kept (failed, or beyond the size limit).")
        return self.member(self.member_realizations.index(realization))

    def member(self, k: int) -> npt.NDArray[np.int64]:
        """Lithology of the k-th kept realization on the ensemble's cells (shape ``cell_shape``)."""
        blob = self.members[k]
        if isinstance(self.grid, OctreeGrid):
            starts, lith = octree_union.decode_leaves(self.grid, blob)
            return octree_union.values_on(self._union_starts(), starts, lith).astype(np.int64)
        return self._shaped(np.frombuffer(zlib.decompress(blob), dtype=np.uint8).astype(np.int64))

    def member_surface_meshes(self, k: int) -> Optional[List[Optional[Mesh]]]:
        """Surfaces of the k-th kept realization (order of ``surfaces``), or None if not kept."""
        blob = self.member_surfaces[k] if k < len(self.member_surfaces) else b""
        return ensemble_surfaces.decode_surfaces(blob, self._origin()) if blob else None

    def has_surfaces(self) -> bool:
        """Whether every kept realization has its surfaces."""
        return bool(self.members) and len(self.member_surfaces) == len(self.members) and all(self.member_surfaces)

    def member_stack(self) -> npt.NDArray[np.int64]:
        """All kept realizations, shape (n_members, n_cells)."""
        return np.stack([self.member(k).reshape(-1) for k in range(len(self.members))])

    def medoid_realization(self) -> int:
        """Realization index of the medoid among the kept realizations (volume-weighted)."""
        k = stats.medoid_index(self.member_stack(), self.cell_volumes().reshape(-1))
        return self.member_realizations[k]

    # --- file ----------------------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        """
        Save the ensemble as a file (JSON, gzip-compressed; extension ``.wbgeo_sme`` is added
        if missing). Load it again with :meth:`load` or the Load Structural Model Ensemble component.
        """
        path = Path(path)
        if not path.name.endswith(FILE_EXTENSION):
            path = path.with_name(path.name + FILE_EXTENSION)
        path.write_bytes(gzip.compress(self.model_dump_json().encode("utf-8"), compresslevel=6))
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "StructuralModelEnsemble":
        """Load an ensemble saved with :meth:`save` (plain JSON files are read as well)."""
        data = Path(path).read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        return cls.model_validate_json(data)

    def summary_text(self) -> str:
        """Plain text summary for logs and inspectors."""
        lines = [f"Structural Model Ensemble: {self.n_realizations} realizations on a "
                 f"{type(self.grid).__name__} ({int(np.prod(self.counts.shape[:1]))} cells), "
                 f"{len(self.unit_names)} units.",
                 f"Mean entropy: {self.mean_entropy():.3f} bits." if self.n_realizations else "No realizations yet.",
                 f"Kept realizations: {len(self.members)} ({self.kept_mb():.1f} MB compressed, "
                 f"{'with' if self.has_surfaces() else 'without'} surfaces).",
                 self.run.report().summary_text()]
        return "\n".join(lines)
