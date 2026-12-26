"""Initial and boundary values from an earlier simulation.

Every problem builder can take the results of an earlier simulation (a
``SimulationResults``) and use them as the initial state and/or as fixed
boundary values of the new problem. The typical use is hierarchical
modelling: a coarse model of a large area gives the values for a finer model
of a smaller area inside it. The same mechanism also covers a restart, or a
transient run that starts from a steady state on the same mesh.

How the values are obtained
---------------------------
The earlier results store, per time step, the solver's mesh (nodes, cells,
VTK cell types) and the solution at its nodes. Both supported solvers (SfePy
and GOLEM) use first-order Lagrange elements, so the earlier solution is
known everywhere inside the earlier mesh: in each element it is the linear
(tetrahedra) or trilinear (hexahedra) combination of the element's nodal
values. ``earlier_values_for_mesh`` evaluates exactly this finite-element
solution at every node of the new mesh:

1. The new mesh's nodes are mapped into the frame of the earlier mesh
   (both meshes may be rotated or shifted; the frames are stored as 4x4
   world-to-frame matrices on ``MeshResults.hierarchy_world_to_frame`` and
   ``SimulationResults.mesh_world_to_frame``).
2. Each node is located in the earlier mesh: VTK's cell locator gives a
   candidate element, which is then checked exactly (VTK accepts points up to
   ~1e-3 outside an element in parametric coordinates; the neighbouring
   elements are searched when the candidate does not contain the node).
3. The element's shape functions give the value.
4. Nodes that lie slightly outside the earlier mesh (round-off, e.g. where
   both meshes share a face) are projected onto the nearest point of the
   earlier mesh within ``outside_tolerance``; nodes further outside are an
   error.

This reproduced GOLEM's own evaluation of its solution (PointValueSampler)
to 5e-8 relative on model 1 (see the hierarchical coupling verification).

Limits
------
- First-order volume elements only (linear tetrahedra and hexahedra); lower-
  dimensional elements of the earlier mesh (2D fault or 1D well elements of
  GOLEM) are ignored, quadratic elements are refused.
- Only scalar nodal values are transferred (all of them, or the ones selected
  with ``variables``); no fluxes. Pressure and temperature get common names,
  so they pass between solvers (GOLEM ``pore_pressure`` = SfePy ``p``); other
  variables keep the earlier solver's names. The generated builders use only
  pressure and temperature; custom inputs get every transferred variable.
- Interpolating to nodes is not conservative: the heat content of the initial
  state can differ slightly from the earlier model's.
- The coupling is one-way: the earlier values do not know the finer geology
  of the new model, so its boundary should lie far enough from the features
  that are refined.
"""
import logging
import os
from enum import StrEnum
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import typing
from pydantic import BaseModel, ConfigDict
from pydantic_numpy.typing import NpNDArrayFp64
from py_api_wbgeo.nodesapi import AnnotatedScriptType

from core import workbench_palette as palette
from core.object_components import MeshResults, SimulationResults

logger = logging.getLogger(__name__)


class EarlierResultsUse(StrEnum):
    """What the values of an earlier simulation are used for."""
    INITIAL_AND_BOUNDARY = "initial_and_boundary"
    INITIAL_ONLY = "initial_only"
    BOUNDARY_ONLY = "boundary_only"


EarlierResultsUseType = typing.Annotated[
    EarlierResultsUse,
    AnnotatedScriptType(name='EarlierResultsUse', identifier='wbgeo::EarlierResultsUse',
                        controlled='Select|' + '|'.join(u.value for u in EarlierResultsUse),
                        color=palette.PARAMETER),
]

#: The six faces of a mesh, as named in MeshResults.point_sets.
BOUNDARY_FACES: Tuple[str, ...] = ("left", "right", "front", "back", "bottom", "top")

#: Solver variable name -> WBGeo variable name, per solver.
_TO_COMMON = {
    "sfepy": {"p": "pressure", "T": "temperature"},
    "golem": {"pore_pressure": "pressure", "temperature": "temperature"},
}
#: WBGeo variable name -> solver variable name, per solver.
SOLVER_VARIABLE_NAMES = {solver: {v: k for k, v in names.items()} for solver, names in _TO_COMMON.items()}
#: The variables the generated problems (hydrothermal builders) can use.
COMMON_VARIABLES: Tuple[str, ...] = ("pressure", "temperature")


def to_solver_names(values: Dict[str, np.ndarray], solver: str) -> Dict[str, np.ndarray]:
    """Values under the variable names of ``solver``: pressure and temperature
    renamed, every other variable unchanged. Pressure and temperature first."""
    names = SOLVER_VARIABLE_NAMES.get(solver, {})
    order = [k for k in COMMON_VARIABLES if k in values] + sorted(k for k in values if k not in COMMON_VARIABLES)
    return {names.get(k, k): np.asarray(values[k], dtype=float) for k in order}


def available_variables(results: SimulationResults, time: Optional[float] = None) -> List[str]:
    """Scalar nodal variables of ``results`` (solver names) that can be transferred."""
    node_data = results.node_data_by_time[select_time(results, time)]
    return sorted(k for k, v in node_data.items() if np.ndim(v) == 1)


def _per_cell_message(names: List[str], solver: Optional[str]) -> str:
    """Why variables the earlier simulation stores per cell cannot be transferred."""
    message = (f" Stored per cell: {', '.join(repr(n) for n in names)}. Only values at the nodes can be "
               f"transferred, because a value per cell is not unique at the nodes.")
    if solver == "golem":
        message += (" In a custom GOLEM file, write the quantity as a first-order Lagrange AuxVariable "
                    "to get values at the nodes.")
    return message


def _select_fields(results: SimulationResults, t: float,
                   variables: Optional[Iterable[str]]) -> Dict[str, np.ndarray]:
    """Nodal fields of ``results`` at time ``t``, under common names (pressure,
    temperature) or the solver's own. ``variables`` (solver or common names;
    None or empty: all scalar variables) selects some."""
    to_common = _TO_COMMON.get(results.solver or "", {})
    node_data = results.node_data_by_time[t]
    scalar = {k: v for k, v in node_data.items() if np.ndim(v) == 1}
    skipped = sorted(set(node_data) - set(scalar))
    by_name = {}
    for k in scalar:
        by_name[k] = k
        by_name.setdefault(to_common.get(k, k), k)
    wanted = [v.strip() for v in (variables or []) if v and v.strip()]
    if wanted:
        unknown = [v for v in wanted if v not in by_name]
        if unknown:
            cell_data = (results.cell_data_by_time or {}).get(t) or {}
            per_cell = [v for v in unknown if v in cell_data and v not in node_data]
            raise ValueError(
                f"The earlier simulation has no scalar nodal variable {', '.join(repr(u) for u in unknown)}; "
                f"available: {', '.join(sorted(scalar)) or 'none'}"
                + (f" (not scalar: {', '.join(skipped)})" if skipped else "") + "."
                + (_per_cell_message(per_cell, results.solver) if per_cell else ""))
        chosen = list(dict.fromkeys(by_name[v] for v in wanted))
    else:
        chosen = sorted(scalar)
        if skipped:
            logger.info("Not transferred (not scalar): %s.", ", ".join(skipped))
    return {to_common.get(k, k): np.asarray(scalar[k], dtype=float) for k in chosen}

#: Nodes this far outside the earlier mesh (relative to the length of its
#: bounding-box diagonal) are projected onto it; further out is an error.
DEFAULT_OUTSIDE_TOLERANCE = 1e-4

# Tolerance on barycentric / parametric coordinates for "inside an element".
_INSIDE_EPS = 1e-9


class EarlierSimulationValues(BaseModel):
    """Values of an earlier simulation at the nodes of a problem's mesh.

    Stored on a problem builder; the builder turns them into initial values
    and/or fixed boundary values. Self-contained: no reference to the earlier
    results or to files.

    Attributes:
        use: initial values, boundary values or both.
        values: variable name -> one value per node of the problem's mesh, in
            the mesh's node order. Pressure and temperature under their common
            names ("pressure", "temperature"), other variables under the
            earlier solver's names.
        source_solver: solver of the earlier simulation ("sfepy", "golem").
        source_time: time step of the earlier simulation the values come from.
        nodes_projected: number of nodes that lay slightly outside the earlier
            mesh and were projected onto it.
        max_distance_outside: largest such distance (model units; measured to the
            clamped point in the element, so an upper bound of the true distance).
        source_formations: names of the formations (and fault zones) of the
            earlier simulation; empty if the results do not name them.
    """
    model_config = ConfigDict(frozen=True)

    use: EarlierResultsUse = EarlierResultsUse.INITIAL_AND_BOUNDARY
    values: Dict[str, NpNDArrayFp64]
    source_solver: Optional[str] = None
    source_time: float = 0.0
    nodes_projected: int = 0
    max_distance_outside: float = 0.0
    source_formations: List[str] = []

    @property
    def for_initial(self) -> bool:
        return self.use in (EarlierResultsUse.INITIAL_AND_BOUNDARY, EarlierResultsUse.INITIAL_ONLY)

    @property
    def for_boundary(self) -> bool:
        return self.use in (EarlierResultsUse.INITIAL_AND_BOUNDARY, EarlierResultsUse.BOUNDARY_ONLY)

    def warn_new_formations(self, formations: Iterable[str]) -> List[str]:
        """Warn about formations of the new model that the earlier simulation
        did not have: its values (in particular the boundary values) were
        computed without them. Returns these formations."""
        if not self.source_formations:
            return []
        new = sorted(set(formations) - set(self.source_formations))
        if new:
            logger.warning(
                "The earlier simulation has no formation named %s: its %s were computed without "
                "this rock. Check whether that matters, especially where the formation reaches "
                "the boundary of this model.",
                ", ".join(repr(n) for n in new),
                {EarlierResultsUse.INITIAL_ONLY: "initial values",
                 EarlierResultsUse.BOUNDARY_ONLY: "boundary values"}.get(self.use, "initial and boundary values"))
        return new

    def solver_values(self, solver: str) -> Dict[str, np.ndarray]:
        """All values under the variable names of ``solver`` (pressure and
        temperature renamed, other variables unchanged)."""
        return to_solver_names(self.values, solver)

    def generated_problem_values(self, solver: str) -> Dict[str, np.ndarray]:
        """Pressure and temperature only, under the names of ``solver``: what a
        generated (hydrothermal) problem can use. Logs the other variables."""
        unused = sorted(k for k in self.values if k not in COMMON_VARIABLES)
        if unused:
            logger.info("A generated problem uses only pressure and temperature; not used: %s.",
                        ", ".join(unused))
        return to_solver_names({k: v for k, v in self.values.items() if k in COMMON_VARIABLES}, solver)

    def source(self) -> Dict[str, str]:
        """Short provenance record for the results of the new simulation."""
        return {
            "solver": str(self.source_solver),
            "time": repr(float(self.source_time)),
            "use": self.use.value,
            "variables": ", ".join(sorted(self.values)),
        }

    def check_mesh(self, mesh_results: MeshResults) -> None:
        """The values belong to this mesh, and boundary values have all six faces."""
        n = len(mesh_results.nodes)
        for name, arr in self.values.items():
            if len(arr) != n:
                raise ValueError(
                    f"The earlier simulation's {name} values were computed for a mesh with {len(arr)} "
                    f"nodes, but this mesh has {n}. Connect the earlier results again.")
        if self.for_boundary:
            sets = mesh_results.point_sets or {}
            missing = [f for f in BOUNDARY_FACES if len(sets.get(f, [])) == 0]
            if missing:
                raise ValueError(
                    "Boundary values from an earlier simulation need the mesh's six boundary faces, "
                    f"but these are missing: {', '.join(missing)}.")

    def boundary_node_ids(self, mesh_results: MeshResults) -> np.ndarray:
        """Ids of the nodes on any of the six faces (sorted, unique)."""
        sets = mesh_results.point_sets or {}
        return np.unique(np.concatenate([np.asarray(sets.get(f, []), dtype=np.int64) for f in BOUNDARY_FACES]))

    def save_npz(self, path: str, mesh_results: MeshResults, solver: str) -> str:
        """Write the values for a solver input file: node coordinates ("coors"),
        one array per variable under the solver's names, the node ids of each
        face ("face_left", ...) and what the values are for ("use")."""
        sets = mesh_results.point_sets or {}
        faces = {f"face_{f}": np.asarray(sets.get(f, []), dtype=np.int64) for f in BOUNDARY_FACES}
        np.savez(path, coors=np.asarray(mesh_results.nodes, dtype=float), use=np.array(self.use.value),
                 **self.solver_values(solver), **faces)
        return path


# -----------------------------------------------------------------------------
# Public entry point
# -----------------------------------------------------------------------------

def earlier_values_for_mesh(
    earlier_results: SimulationResults,
    mesh_results: MeshResults,
    use: EarlierResultsUse = EarlierResultsUse.INITIAL_AND_BOUNDARY,
    time: Optional[float] = None,
    outside_tolerance: float = DEFAULT_OUTSIDE_TOLERANCE,
    variables: Optional[Iterable[str]] = None,
) -> EarlierSimulationValues:
    """Evaluate an earlier simulation at every node of ``mesh_results``.

    :param earlier_results: Results of the earlier simulation (SfePy or GOLEM).
    :param mesh_results: Mesh of the new problem. It must lie inside the earlier mesh.
    :param use: What the values will be used for (stored with them).
    :param time: Time step of the earlier simulation; None for the last one.
    :param outside_tolerance: Nodes up to this distance outside the earlier mesh,
        relative to its bounding-box diagonal, are projected onto it.
    :param variables: Nodal variables to transfer, by the earlier solver's names
        (e.g. "pore_pressure", "T", "disp_x") or as "pressure" / "temperature".
        None or empty: all scalar nodal variables.
    :return: The values per node (pressure and temperature under their common
        names, other variables under the earlier solver's names).
    """
    use = EarlierResultsUse(use)
    t = select_time(earlier_results, time)
    solver = earlier_results.solver
    fields = _select_fields(earlier_results, t, variables)
    if not fields:
        raise ValueError(
            f"The earlier simulation ({solver or 'unknown solver'}) has no scalar values at its nodes "
            f"(found: {sorted(earlier_results.node_data_by_time[t])}).")

    interpolator = FEInterpolator(
        earlier_results.nodes_by_time[t], earlier_results.cells_by_time[t], earlier_results.celltypes_by_time[t])
    points = target_points_in_earlier_frame(mesh_results, earlier_results)
    values, n_projected, max_dist = interpolator.interpolate(fields, points, outside_tolerance)
    if n_projected:
        logger.info("%d of %d nodes lay up to %.3g outside the earlier mesh and were projected onto it.",
                    n_projected, len(points), max_dist)
    logger.info("Took %s from the earlier %s simulation at t = %g for %d nodes (%s).",
                " and ".join(sorted(values)), solver, t, len(points), use.value)
    return EarlierSimulationValues(
        use=use, values=values, source_solver=solver, source_time=float(t),
        nodes_projected=int(n_projected), max_distance_outside=float(max_dist),
        source_formations=sorted({str(n) for n in (earlier_results.block_names or {}).values()}))


def select_time(results: SimulationResults, time: Optional[float]) -> float:
    """The stored time step for ``time`` (None: the last one)."""
    times = sorted(results.node_data_by_time)
    if not times:
        raise ValueError("The earlier simulation results contain no time steps.")
    if time is None:
        return times[-1]
    scale = max(1.0, abs(times[-1]))
    for t in times:
        if abs(t - time) <= 1e-9 * scale:
            return t
    raise ValueError(f"The earlier simulation has no time step {time!r}; available: {times}.")


def pre_check_mesh_inside_earlier_results(mesh_results: MeshResults,
                                           earlier_results: Optional[SimulationResults] = None) -> None:
    """Pre-check: the mesh lies inside the earlier simulation's mesh (bounding boxes)."""
    if earlier_results is None:
        return
    t = select_time(earlier_results, None)
    nodes = np.asarray(earlier_results.nodes_by_time[t], dtype=float)
    lo, hi = nodes.min(axis=0), nodes.max(axis=0)
    tol = DEFAULT_OUTSIDE_TOLERANCE * float(np.linalg.norm(hi - lo))
    pts = target_points_in_earlier_frame(mesh_results, earlier_results)
    outside = np.any((pts < lo - tol) | (pts > hi + tol), axis=1)
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} of {len(pts)} mesh nodes lie outside the earlier simulation's "
            f"model (x {lo[0]:g}..{hi[0]:g}, y {lo[1]:g}..{hi[1]:g}, z {lo[2]:g}..{hi[2]:g} in its "
            f"frame). The new mesh must lie inside the earlier model.")


def target_points_in_earlier_frame(mesh_results: MeshResults, earlier_results: SimulationResults) -> np.ndarray:
    """The mesh's nodes in the coordinate frame of the earlier simulation's mesh."""
    nodes = np.asarray(mesh_results.nodes, dtype=float)
    to_mesh = _frame(getattr(mesh_results, "hierarchy_world_to_frame", None))
    to_earlier = _frame(getattr(earlier_results, "mesh_world_to_frame", None))
    matrix = to_earlier @ np.linalg.inv(to_mesh)
    return nodes @ matrix[:3, :3].T + matrix[:3, 3]


def _frame(matrix) -> np.ndarray:
    if matrix is None:
        return np.eye(4)
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError("A mesh frame must be a finite 4x4 matrix.")
    return m


# -----------------------------------------------------------------------------
# Preparing a hierarchical model without running it in WBGeo
# -----------------------------------------------------------------------------

def transfer_points(coarse_mesh: MeshResults, fine_mesh: MeshResults) -> Dict[str, object]:
    """The points where a coarse simulation run outside WBGeo has to be sampled
    to give the initial and boundary values of ``fine_mesh``: the fine mesh's
    own nodes, in the coarse mesh's frame and in their own.

    Sampling the coarse solution exactly there (e.g. with MOOSE's
    PointValueSampler) gives the same values as the ``earlier_results`` input
    of the builders. The result has the layout of the hierarchical mesh
    exporters' ``boundary_nodes`` argument:

    - "big_frame" / "small_frame": face -> rows [NodeID, X, Y, Z] of the fine
      nodes on that face, in the coarse / fine frame (NodeID: fine node index);
    - "inside_nodes": {"big_frame": ..., "small_frame": ...}: every fine node
      (for the initial state), same columns;
    - "transformation_parameters": the 4x4 world-to-frame matrices of both
      meshes and "big_to_small_matrix" (coarse frame -> fine frame).
    """
    to_coarse = _frame(getattr(coarse_mesh, "hierarchy_world_to_frame", None))
    to_fine = _frame(getattr(fine_mesh, "hierarchy_world_to_frame", None))
    fine_nodes = np.asarray(fine_mesh.nodes, dtype=float)
    fine_to_coarse = to_coarse @ np.linalg.inv(to_fine)
    in_coarse = fine_nodes @ fine_to_coarse[:3, :3].T + fine_to_coarse[:3, 3]

    coarse_nodes = np.asarray(coarse_mesh.nodes, dtype=float)
    lo, hi = coarse_nodes.min(axis=0), coarse_nodes.max(axis=0)
    tol = DEFAULT_OUTSIDE_TOLERANCE * float(np.linalg.norm(hi - lo))
    outside = np.any((in_coarse < lo - tol) | (in_coarse > hi + tol), axis=1)
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} of {len(in_coarse)} nodes of the fine mesh lie outside the coarse mesh "
            f"(x {lo[0]:g}..{hi[0]:g}, y {lo[1]:g}..{hi[1]:g}, z {lo[2]:g}..{hi[2]:g} in its frame). "
            "The fine mesh must lie inside the coarse one.")
    sets = fine_mesh.point_sets or {}
    missing = [f for f in BOUNDARY_FACES if len(sets.get(f, [])) == 0]
    if missing:
        raise ValueError(f"The fine mesh has no nodes on the faces {', '.join(missing)}.")

    def rows(ids, xyz):
        return np.column_stack([ids.astype(float), xyz[ids]])

    big, small = {}, {}
    for face in BOUNDARY_FACES:
        ids = np.unique(np.asarray(sets[face], dtype=np.int64))
        big[face], small[face] = rows(ids, in_coarse), rows(ids, fine_nodes)
    every = np.arange(len(fine_nodes), dtype=np.int64)
    return {
        "big_frame": big,
        "small_frame": small,
        "inside_nodes": {"big_frame": rows(every, in_coarse), "small_frame": rows(every, fine_nodes)},
        "transformation_parameters": {
            "world_to_big_matrix": to_coarse.tolist(),
            "world_to_small_matrix": to_fine.tolist(),
            "big_to_small_matrix": (to_fine @ np.linalg.inv(to_coarse)).tolist(),
        },
    }


_TRANSFER_POINTS_README = """\
Points of the fine mesh where the coarse simulation is sampled
==============================================================

Sample the coarse solution at these points (e.g. with MOOSE's
PointValueSampler, or by evaluating its finite-element solution) to get the
initial and boundary values of the fine model.

big_frame/    coordinates in the frame of the coarse mesh (sample here)
small_frame/  the same points in the frame of the fine mesh
  <face>_boundary_nodes.csv  nodes on one face of the fine mesh
                             (left/right = x min/max, front/back = y min/max,
                             bottom/top = z min/max)
  inside_nodes.csv           every node of the fine mesh (initial state)
Columns: NodeID (node index in the fine mesh), X, Y, Z.

transformation_parameters.json  4x4 world-to-frame matrices of both meshes and
                                big_to_small_matrix (coarse frame -> fine frame)
"""


def write_transfer_points(coarse_mesh: MeshResults, fine_mesh: MeshResults, directory: str) -> List[str]:
    """Write ``transfer_points`` as CSV files (see the README.txt written with
    them). Returns the written paths, relative to ``directory``."""
    import json
    points = transfer_points(coarse_mesh, fine_mesh)
    written = []

    def _write(relative, rows):
        path = os.path.join(directory, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savetxt(path, rows, delimiter=",", header="NodeID,X,Y,Z", comments="",
                   fmt=["%d", "%.17g", "%.17g", "%.17g"])
        written.append(relative)

    for frame in ("big_frame", "small_frame"):
        for face, rows in points[frame].items():
            _write(f"{frame}/{face}_boundary_nodes.csv", rows)
        _write(f"{frame}/inside_nodes.csv", points["inside_nodes"][frame])
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "transformation_parameters.json"), "w", encoding="utf-8") as handle:
        json.dump(points["transformation_parameters"], handle, indent=4)
    with open(os.path.join(directory, "README.txt"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(_TRANSFER_POINTS_README)
    return written + ["transformation_parameters.json", "README.txt"]


def write_earlier_values_files(
    earlier_results: SimulationResults,
    mesh_results: MeshResults,
    directory: str,
    use: EarlierResultsUse = EarlierResultsUse.INITIAL_AND_BOUNDARY,
    time: Optional[float] = None,
    variables: Optional[Iterable[str]] = None,
) -> List[str]:
    """Evaluate an earlier simulation at the nodes of ``mesh_results`` and write
    the values as files, without building or running a problem: the same
    ``BC_<face>.csv`` / ``IC_<variable>.csv`` files a custom GOLEM input gets
    (see ``write_golem_csv_files``), e.g. for a fine model run outside WBGeo.
    Variable names follow GOLEM (pore_pressure, temperature, others unchanged).
    Returns the file names written."""
    values = earlier_values_for_mesh(earlier_results, mesh_results, use=use, time=time, variables=variables)
    return write_golem_csv_files(mesh_results, values.solver_values("golem"), directory, values.use)


# -----------------------------------------------------------------------------
# Finite-element evaluation
# -----------------------------------------------------------------------------

# VTK cell types handled exactly; VOXEL is a hexahedron with another node order.
_TETRA, _VOXEL, _HEXAHEDRON = 10, 11, 12
_VOXEL_TO_HEX = np.array([0, 1, 3, 2, 4, 5, 7, 6])
# Natural coordinates of the 8 hexahedron nodes (VTK order).
_HEX_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)


class FEInterpolator:
    """Evaluates a first-order nodal FE solution at arbitrary points.

    :param nodes: (n, 3) node coordinates of the solver mesh.
    :param cells: flat VTK cell array ([k, i0, .., ik-1, k, ...]).
    :param celltypes: VTK cell type per cell.
    """

    def __init__(self, nodes, cells, celltypes):
        import vtk
        self.nodes = np.asarray(nodes, dtype=float)
        cells = np.asarray(cells, dtype=np.int64)
        celltypes = np.asarray(celltypes, dtype=np.int64)
        generic = vtk.vtkGenericCell()
        tets, hexes, skipped, refused = [], [], 0, {}
        i = 0
        for ct in celltypes:
            k = int(cells[i])
            conn = cells[i + 1:i + 1 + k]
            i += k + 1
            if ct == _TETRA:
                tets.append(conn)
            elif ct == _HEXAHEDRON:
                hexes.append(conn)
            elif ct == _VOXEL:
                hexes.append(conn[_VOXEL_TO_HEX])
            else:
                generic.SetCellType(int(ct))
                if generic.GetCellDimension() < 3:
                    skipped += 1          # 2D fault / 1D well elements, boundary faces
                else:
                    refused[int(ct)] = refused.get(int(ct), 0) + 1
        if refused:
            raise ValueError(
                "The earlier simulation's mesh contains volume elements that cannot be evaluated "
                f"(VTK cell types {refused}); only first-order tetrahedra and hexahedra are supported.")
        self.tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
        self.hexes = np.asarray(hexes, dtype=np.int64).reshape(-1, 8)
        if len(self.tets) + len(self.hexes) == 0:
            raise ValueError("The earlier simulation's mesh contains no volume elements.")
        if skipped:
            logger.debug("Ignoring %d lower-dimensional elements of the earlier mesh.", skipped)
        self._build_vtk_grid()

    # -- geometry -----------------------------------------------------------

    def _build_vtk_grid(self):
        import pyvista as pv
        import vtk
        parts, types = [], []
        if len(self.tets):
            parts.append(np.c_[np.full(len(self.tets), 4), self.tets].ravel())
            types.append(np.full(len(self.tets), _TETRA, dtype=np.uint8))
        if len(self.hexes):
            parts.append(np.c_[np.full(len(self.hexes), 8), self.hexes].ravel())
            types.append(np.full(len(self.hexes), _HEXAHEDRON, dtype=np.uint8))
        # Cell ids of the grid: tets first (0..n_tet-1), then hexes.
        self.grid = pv.UnstructuredGrid(np.concatenate(parts), np.concatenate(types), self.nodes)
        self.locator = vtk.vtkStaticCellLocator()
        self.locator.SetDataSet(self.grid)
        self.locator.BuildLocator()
        self.n_tet = len(self.tets)
        self.connectivity = [*self.tets, *self.hexes]  # per grid cell id (object list, small use only)
        lo, hi = self.nodes.min(axis=0), self.nodes.max(axis=0)
        self.diagonal = float(np.linalg.norm(hi - lo))
        self._node_cells = None
        self._centroid_tree = None

    def _neighbour_index(self):
        """node -> cells (CSR) and a KD tree of cell centroids, built on first use."""
        if self._node_cells is None:
            from scipy.spatial import cKDTree
            cell_ids, node_ids = [], []
            for cid, conn in enumerate(self.connectivity):
                cell_ids.extend([cid] * len(conn))
                node_ids.extend(conn.tolist())
            order = np.argsort(node_ids, kind="stable")
            node_ids = np.asarray(node_ids)[order]
            self._cells_by_node = np.asarray(cell_ids)[order]
            self._node_ptr = np.searchsorted(node_ids, np.arange(len(self.nodes) + 1))
            centroids = np.array([self.nodes[c].mean(axis=0) for c in self.connectivity])
            self._centroid_tree = cKDTree(centroids)
            self._node_cells = True
        return self._cells_by_node, self._node_ptr, self._centroid_tree

    # -- shape functions ----------------------------------------------------

    def _weights(self, cell_ids: np.ndarray, points: np.ndarray):
        """Shape-function weights of ``points`` in ``cell_ids``.

        Returns (weights (n, 8) zero-padded, connectivity (n, 8) padded with 0,
        inside measure (n,): min barycentric/parametric distance to the
        element's faces; >= -eps means inside).
        """
        n = len(cell_ids)
        w = np.zeros((n, 8))
        conn = np.zeros((n, 8), dtype=np.int64)
        inside = np.full(n, -np.inf)
        is_tet = cell_ids < self.n_tet
        if is_tet.any():
            t = self.tets[cell_ids[is_tet]]
            a = self.nodes[t[:, 0]]
            m = np.stack([self.nodes[t[:, 1]] - a, self.nodes[t[:, 2]] - a, self.nodes[t[:, 3]] - a], axis=2)
            lam = np.linalg.solve(m, (points[is_tet] - a)[:, :, None])[:, :, 0]
            bary = np.c_[1.0 - lam.sum(axis=1), lam]
            w[is_tet, :4] = bary
            conn[is_tet, :4] = t
            inside[is_tet] = bary.min(axis=1)
        if (~is_tet).any():
            h = self.hexes[cell_ids[~is_tet] - self.n_tet]
            r, ok = _hex_natural_coords(self.nodes[h], points[~is_tet])
            w[~is_tet] = _hex_shape(r)
            conn[~is_tet] = h
            meas = np.minimum(r, 1.0 - r).min(axis=1)
            meas[~ok] = -np.inf
            inside[~is_tet] = meas
        return w, conn, inside

    def _clamped_weights(self, cell_ids, points):
        """Weights for points on/near an element: clamp to the element."""
        w, conn, _ = self._weights(cell_ids, points)
        is_tet = cell_ids < self.n_tet
        if is_tet.any():
            b = np.clip(w[is_tet, :4], 0.0, None)
            w[is_tet, :4] = b / b.sum(axis=1, keepdims=True)
        if (~is_tet).any():
            h = self.hexes[cell_ids[~is_tet] - self.n_tet]
            r, _ = _hex_natural_coords(self.nodes[h], points[~is_tet])
            w[~is_tet] = _hex_shape(np.clip(r, 0.0, 1.0))
        return w, conn

    # -- evaluation ---------------------------------------------------------

    def locate(self, points: np.ndarray, outside_tolerance: float = DEFAULT_OUTSIDE_TOLERANCE):
        """Element and weights for every point.

        Returns (weights (n, 8), connectivity (n, 8), number of projected
        points, largest projection distance).
        """
        points = np.asarray(points, dtype=float)
        n = len(points)
        cand = np.fromiter((self.locator.FindCell(p) for p in points), dtype=np.int64, count=n)
        w = np.zeros((n, 8))
        conn = np.zeros((n, 8), dtype=np.int64)
        found = cand >= 0
        if found.any():
            ww, cc, ins = self._weights(cand[found], points[found])
            ok = ins >= -_INSIDE_EPS
            idx = np.flatnonzero(found)[ok]
            w[idx], conn[idx] = ww[ok], cc[ok]
            found[np.flatnonzero(found)[~ok]] = False
        # Candidates that do not contain the point (VTK's tolerance), and points
        # VTK did not place: search the neighbourhood exactly.
        rest = np.flatnonzero(~found)
        if len(rest):
            ww, cc, ok = self._search_neighbours(points[rest], cand[rest])
            w[rest[ok]], conn[rest[ok]] = ww[ok], cc[ok]
            found[rest[ok]] = True
        # Still outside: project onto the earlier mesh within the tolerance.
        rest = np.flatnonzero(~found)
        max_dist = 0.0
        if len(rest):
            tol = outside_tolerance * self.diagonal
            cells, closest, _ = self._closest(points[rest])
            ww, cc = self._clamped_weights(cells, closest)
            # Distance to the point the clamped weights describe (VTK's own
            # distance is 0 for points within its parametric tolerance).
            projected = np.einsum("nk,nkd->nd", ww, self.nodes[cc])
            dist = np.linalg.norm(points[rest] - projected, axis=1)
            far = dist > tol
            if far.any():
                worst = float(dist.max())
                raise ValueError(
                    f"{int(far.sum())} of {n} mesh nodes lie outside the earlier simulation's mesh "
                    f"(up to {worst:.4g} model units; tolerance {tol:.3g}). The new mesh must lie "
                    "inside the earlier model.")
            w[rest], conn[rest] = ww, cc
            max_dist = float(dist.max())
        return w, conn, len(rest), max_dist

    def interpolate(self, fields: Dict[str, np.ndarray], points: np.ndarray,
                    outside_tolerance: float = DEFAULT_OUTSIDE_TOLERANCE):
        """Evaluate nodal fields at ``points``. Returns (values, n projected, max distance)."""
        w, conn, n_proj, max_dist = self.locate(points, outside_tolerance)
        out = {}
        for name, values in fields.items():
            values = np.asarray(values, dtype=float)
            if len(values) != len(self.nodes):
                raise ValueError(f"Field {name!r} has {len(values)} values for {len(self.nodes)} nodes.")
            out[name] = (w * values[conn]).sum(axis=1)
            if not np.isfinite(out[name]).all():
                raise ValueError(f"The earlier simulation's {name} is not finite at all nodes used.")
        return out, n_proj, max_dist

    def _search_neighbours(self, points, cand, k: int = 24):
        """Exact search among the cells around the VTK candidate and the k cells
        with the nearest centroids. Returns (weights, conn, found mask)."""
        cells_by_node, ptr, tree = self._neighbour_index()
        n = len(points)
        _, near = tree.query(points, k=min(k, tree.n))
        near = np.atleast_2d(near).reshape(n, -1)
        best_w = np.zeros((n, 8))
        best_c = np.zeros((n, 8), dtype=np.int64)
        best_in = np.full(n, -np.inf)
        for j in range(n):
            ids = set(near[j].tolist())
            if cand[j] >= 0:
                for node in self.connectivity[cand[j]]:
                    ids.update(cells_by_node[ptr[node]:ptr[node + 1]].tolist())
            ids = np.fromiter(ids, dtype=np.int64)
            ww, cc, ins = self._weights(ids, np.repeat(points[j:j + 1], len(ids), axis=0))
            b = int(np.argmax(ins))
            best_w[j], best_c[j], best_in[j] = ww[b], cc[b], ins[b]
        return best_w, best_c, best_in >= -_INSIDE_EPS

    def _closest(self, points):
        """Closest cell, closest point on it and distance, per point."""
        import vtk
        cells = np.empty(len(points), dtype=np.int64)
        closest = np.empty((len(points), 3))
        dist = np.empty(len(points))
        c = [0.0, 0.0, 0.0]
        cid, sub, d2 = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
        for j, p in enumerate(points):
            self.locator.FindClosestPoint(p, c, cid, sub, d2)
            cells[j], closest[j], dist[j] = int(cid), c, float(d2) ** 0.5
        return cells, closest, dist


def _hex_shape(r: np.ndarray) -> np.ndarray:
    """Trilinear shape functions at natural coordinates r (n, 3) in [0, 1]^3."""
    x, y, z = r[:, 0:1], r[:, 1:2], r[:, 2:3]
    cx, cy, cz = _HEX_CORNERS[:, 0], _HEX_CORNERS[:, 1], _HEX_CORNERS[:, 2]
    return ((cx * x + (1 - cx) * (1 - x)) * (cy * y + (1 - cy) * (1 - y))
            * (cz * z + (1 - cz) * (1 - z)))


def _hex_natural_coords(corners: np.ndarray, points: np.ndarray, iterations: int = 30):
    """Invert the trilinear map of hexahedra (n, 8, 3) for points (n, 3) by Newton.

    Returns (natural coordinates (n, 3), converged mask)."""
    r = np.full((len(points), 3), 0.5)
    cx, cy, cz = _HEX_CORNERS[:, 0], _HEX_CORNERS[:, 1], _HEX_CORNERS[:, 2]
    sx, sy, sz = 2 * cx - 1, 2 * cy - 1, 2 * cz - 1      # d/dx of (c x + (1-c)(1-x))
    scale = np.linalg.norm(corners.max(axis=1) - corners.min(axis=1), axis=1)[:, None]
    converged = np.zeros(len(points), dtype=bool)
    for _ in range(iterations):
        x, y, z = r[:, 0:1], r[:, 1:2], r[:, 2:3]
        fx = cx * x + (1 - cx) * (1 - x)
        fy = cy * y + (1 - cy) * (1 - y)
        fz = cz * z + (1 - cz) * (1 - z)
        n = fx * fy * fz
        residual = np.einsum("nk,nkd->nd", n, corners) - points
        converged = np.linalg.norm(residual, axis=1) <= 1e-12 * scale[:, 0]
        if converged.all():
            break
        dn = np.stack([sx * fy * fz, fx * sy * fz, fx * fy * sz], axis=2)    # (n, 8, 3)
        jac = np.einsum("nkd,nke->nde", corners, dn)                       # d x_d / d r_e
        try:
            step = np.linalg.solve(jac, residual[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            break
        r = r - step
        r = np.clip(r, -1.0, 2.0)   # keep Newton bounded for points far outside
    return r, converged


# -----------------------------------------------------------------------------
# Files for GOLEM
# -----------------------------------------------------------------------------

#: Name of the Exodus file with the values, beside the generated GOLEM input.
GOLEM_VALUES_EXODUS = "earlier_values.e"


def write_values_exodus(mesh_results: MeshResults, values: Dict[str, np.ndarray], path: str) -> str:
    """The mesh as GOLEM gets it, plus one nodal variable per entry of `values`
    (at time 0), for MOOSE's SolutionUserObject. Nodes are matched by
    coordinates, so the exporter's node order does not matter."""
    import netCDF4
    from scipy.spatial import cKDTree
    from core.meshing_components.mesh_format.exodus.Exo_format import (
        export_mesh_results_to_exodus, exodus_type_for)

    exo = export_mesh_results_to_exodus(mesh_results, type=exodus_type_for(mesh_results))
    with open(path, "wb") as stream:
        stream.write(exo.getbuffer())
    nodes = np.asarray(mesh_results.nodes, dtype=float)
    with netCDF4.Dataset(path, "a") as ds:
        coords = np.asarray(ds.variables["coord"][:], dtype=float).T
        dist, idx = cKDTree(nodes).query(coords)
        if dist.max() > 1e-6 * max(float(np.ptp(nodes, axis=0).max()), 1.0):
            raise RuntimeError("The exported GOLEM mesh has nodes that are not mesh nodes.")
        names = list(values)
        ds.createDimension("num_nod_var", len(names))
        # Variable names use the "len_name" dimension, as in the files MOOSE writes.
        if "len_name" not in ds.dimensions:
            ds.createDimension("len_name", 33)
        ds.setncattr("maximum_name_length", 32)
        name_var = ds.createVariable("name_nod_var", "S1", ("num_nod_var", "len_name"))
        width = len(ds.dimensions["len_name"])
        for i, name in enumerate(names):
            name_var[i, :] = netCDF4.stringtochar(np.array([name.ljust(width, "\0")], dtype=f"S{width}"))[0]
        data = np.stack([np.asarray(values[name], dtype=float)[idx] for name in names])
        if int(getattr(ds, "file_size", 0)) == 0:
            # Exodus "normal model" (as the WBGeo exporter writes it, with one
            # "coord" array): all nodal variables in one array. The separate
            # vals_nod_var1..N belong to the "large model" format; readers
            # ignore them here and see zeros.
            var = ds.createVariable("vals_nod_var", "f8", ("time_step", "num_nod_var", "num_nodes"))
            var[0, :, :] = data
        else:
            for i, row in enumerate(data, start=1):
                var = ds.createVariable(f"vals_nod_var{i}", "f8", ("time_step", "num_nodes"))
                var[0, :] = row
    return path


def write_golem_csv_files(mesh_results: MeshResults, values: Dict[str, np.ndarray], directory: str,
                          use: "EarlierResultsUse") -> List[str]:
    """Files for a custom GOLEM input, in the format of the hierarchical
    examples: BC_<face>.csv (x, y, z and every variable, nodes of one face)
    and IC_<variable>.csv (x, y, z, value; all nodes; IC_pressure.csv for
    pore_pressure). Columns in the order pore_pressure, temperature, then
    the other variables by name. The first line is a "# x,y,z,..." header.
    Returns the file names written."""
    os.makedirs(directory, exist_ok=True)
    nodes = np.asarray(mesh_results.nodes, dtype=float)
    first = [n for n in ("pore_pressure", "temperature") if n in values]
    names = first + sorted(n for n in values if n not in first)
    written = []

    def _write(name, rows, columns):
        with open(os.path.join(directory, name), "w", encoding="utf-8", newline="\n") as handle:
            handle.write("# " + ",".join(columns) + "\n")
            np.savetxt(handle, rows, delimiter=",", fmt="%.17g")
        written.append(name)

    use = EarlierResultsUse(use)
    if use != EarlierResultsUse.BOUNDARY_ONLY:
        for name in names:
            short = "pressure" if name == "pore_pressure" else name
            _write(f"IC_{short}.csv", np.column_stack([nodes, values[name]]), ["x", "y", "z", name])
    if use != EarlierResultsUse.INITIAL_ONLY:
        sets = mesh_results.point_sets or {}
        for face in BOUNDARY_FACES:
            ids = np.unique(np.asarray(sets.get(face, []), dtype=np.int64))
            _write(f"BC_{face}.csv", np.column_stack([nodes[ids]] + [values[n][ids] for n in names]),
                   ["x", "y", "z", *names])
    return written
