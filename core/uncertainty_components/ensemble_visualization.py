"""
Plots and report of a Structural Model Ensemble (the future inspectors, stage 4).

- :func:`plot_ensemble_2D`: a section through the ensemble showing the nominal model, the
  most likely unit, the entropy, the probability of one unit, or the number of units per cell.
- :func:`plot_unit_boundaries_2D`: spaghetti plot, the unit boundaries of all kept
  realizations on a section, with the nominal model and the medoid realization.
- :func:`plot_ensemble_3D`: entropy (cells above a threshold) or the probability of one unit
  (surfaces of equal probability) in 3D.
- :func:`plot_convergence_and_volumes`: mean entropy against the number of realizations and
  the volume of each unit over the realizations.
- :func:`detailed_report`: everything about the ensemble as text.

The unit for the probability is given by name (a free text field in the Workbench: the
units differ from model to model, so a fixed dropdown cannot list them). Sections use
the cell index along the axis, at the finest resolution on an Octree Grid, as in
``plot_structural_model_2D``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyvista as pv
from matplotlib.colors import BoundaryNorm, ListedColormap

from core.structural_modeling_components.structural_modeling_visualization.structural_modeling_visualization import (
    _axis_centers,
    _octree_hexahedra,
    plot_structural_model_2D,
)
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid
from core.structural_modeling_components.structural_objects.structural_objects import GeoMeshType
from core.uncertainty_components.ensemble_types import VOLUME_PREFIX, StructuralModelEnsemble
from core.uncertainty_components.uncertainty_tags import UncertaintyKind
from core.utility.figures import figure_and_axes, finish_figure

Axis = Literal["x", "y", "z"]
_AXIS = {"x": 0, "y": 1, "z": 2}
_AXIS_LABELS = {"x": ("Y", "Z"), "y": ("X", "Z"), "z": ("X", "Y")}


class EnsembleView(StrEnum):
    """What a 2D or 3D ensemble plot shows. A StrEnum so the Workbench passes the value."""

    NOMINAL = "nominal model"
    MOST_LIKELY_UNIT = "most likely unit"
    ENTROPY = "entropy"
    PROBABILITY = "probability of a unit"
    CARDINALITY = "number of units"


# --- helpers -------------------------------------------------------------------------------

def unit_index(ensemble: StructuralModelEnsemble, unit: Optional[Union[str, int]]) -> int:
    """
    Lithology id of a unit given by name (case ignored) or id.

    Raises:
        ValueError: If the unit is missing or unknown; the message lists the units.
    """
    names = ensemble.unit_names
    available = ", ".join(names)
    if unit is None or (isinstance(unit, str) and not unit.strip()):
        raise ValueError(f"Enter the unit whose probability should be shown. Units of this model: {available}.")
    if isinstance(unit, (int, np.integer)) or (isinstance(unit, str) and unit.strip().isdigit()):
        i = int(unit)
        if 0 <= i < len(names):
            return i
    else:
        lowered = [n.lower() for n in names]
        if unit.strip().lower() in lowered:
            return lowered.index(unit.strip().lower())
    raise ValueError(f"Unknown unit '{unit}'. Units of this model: {available}.")


def _section_cells(ensemble: StructuralModelEnsemble, axis: Axis, index: Optional[int]
                   ) -> Tuple[npt.NDArray[np.int64], int, Tuple[float, float, float, float]]:
    """
    Index into the flattened per-cell arrays for every point of a section, shape (n_a, n_b),
    and the section's index and extent (for imshow). One lookup serves all quantities and
    all kept realizations.
    """
    grid = ensemble.grid
    dim = _AXIS[axis]
    centers = _axis_centers(grid)
    n = [len(c) for c in centers]
    if index is None:
        index = n[dim] // 2
    elif not 0 <= index < n[dim]:
        raise ValueError(f"index={index} is outside the grid: along {axis} it must be between 0 and {n[dim] - 1}.")
    a, b = [k for k in range(3) if k != dim]
    ia, ib = np.meshgrid(np.arange(n[a]), np.arange(n[b]), indexing="ij")
    ijk = np.empty((ia.size, 3), dtype=np.int64)
    ijk[:, dim], ijk[:, a], ijk[:, b] = index, ia.ravel(), ib.ravel()
    if isinstance(grid, OctreeGrid):
        cells = ensemble.cells.locate(grid, grid.cell_centers(grid.max_level, ijk))
    else:
        cells = np.ravel_multi_index(ijk.T, tuple(grid.resolution))
    lo = np.array(grid.extent[0::2], dtype=float)
    hi = np.array(grid.extent[1::2], dtype=float)
    return cells.reshape(n[a], n[b]), index, (lo[a], hi[a], lo[b], hi[b])


def _flat(values: np.ndarray) -> np.ndarray:
    return np.asarray(values).reshape(-1)


def _unit_cmap(ensemble: StructuralModelEnsemble) -> Tuple[ListedColormap, BoundaryNorm]:
    n = len(ensemble.unit_names)
    return ListedColormap(ensemble.unit_colors), BoundaryNorm(np.arange(n + 1) - 0.5, n)


def _section_coordinates(cells: np.ndarray, extent) -> Tuple[np.ndarray, np.ndarray]:
    na, nb = cells.shape
    da, db = (extent[1] - extent[0]) / na, (extent[3] - extent[2]) / nb
    return np.meshgrid(extent[0] + (np.arange(na) + 0.5) * da, extent[2] + (np.arange(nb) + 0.5) * db,
                       indexing="ij")


def _nominal_section(ensemble: StructuralModelEnsemble, dim: int, index: int) -> Optional[np.ndarray]:
    if ensemble.nominal is None:
        return None
    frame = ensemble.nominal.structural_frame
    return frame.section(frame.lith_block, dim, index)


def _boundaries(ax: plt.Axes, xs, ys, lith_section: np.ndarray, n_units: int, **style) -> None:
    """Unit boundaries of a categorical section as contour lines (one level between each pair of ids)."""
    if np.unique(lith_section).size > 1:
        ax.contour(xs, ys, lith_section, levels=np.arange(n_units - 1) + 0.5, **style)


def _colorbar(image, ax: plt.Axes, **kwargs):
    """Colour bar exactly as tall as the section (sections are drawn to scale, so often flat)."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.1)
    return ax.figure.colorbar(image, cax=cax, **kwargs)


def _finish_section(ax: plt.Axes, axis: Axis, extent, title: str) -> None:
    ax.set_xlabel(_AXIS_LABELS[axis][0])
    ax.set_ylabel(_AXIS_LABELS[axis][1])
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])


def _require_realizations(ensemble: StructuralModelEnsemble) -> None:
    if ensemble.n_realizations == 0:
        raise ValueError("The ensemble has no successful realizations yet: there is nothing to plot.")


# --- 2D ------------------------------------------------------------------------------------

def plot_ensemble_2D(
        ensemble: StructuralModelEnsemble,
        view: EnsembleView = EnsembleView.ENTROPY,
        *,
        unit: Optional[Union[str, int]] = None,
        axis: Axis = "y",
        index: Optional[int] = None,
        show_nominal_boundaries: bool = True,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Section through the ensemble, normal to ``axis`` at cell ``index`` (empty: the middle).

    Args:
        ensemble: The Structural Model Ensemble.
        view: What to show: the nominal model, the most likely unit per cell, the
            information entropy (bits), the probability of ``unit``, or the number of
            different units per cell.
        unit: Name (or id) of the unit, for the probability.
        axis, index: The section, as in ``plot_structural_model_2D``.
        show_nominal_boundaries: Draw the unit boundaries of the nominal model on top
            (not for the nominal model itself).
        ax, show: Draw into existing axes / show the figure (see ``core.utility.figures``).
    """
    view = EnsembleView(view)
    if view is EnsembleView.NOMINAL:
        if ensemble.nominal is None:
            raise ValueError("This ensemble was made without keeping the nominal model.")
        return plot_structural_model_2D(ensemble.nominal.structural_frame, axis=axis, index=index,
                                        show_input_data=False, title_suffix="nominal model", ax=ax, show=show)
    _require_realizations(ensemble)
    cells, index, extent = _section_cells(ensemble, axis, index)
    fig, ax, own = figure_and_axes(ax, figsize=(10, 6))
    n_units, n = len(ensemble.unit_names), ensemble.n_realizations
    image = dict(origin="lower", extent=extent, interpolation="nearest")

    if view is EnsembleView.MOST_LIKELY_UNIT:
        cmap, norm = _unit_cmap(ensemble)
        im = ax.imshow(_flat(ensemble.most_likely_unit())[cells].T, cmap=cmap, norm=norm, **image)
        bar = _colorbar(im, ax, ticks=range(n_units))
        bar.ax.set_yticklabels(ensemble.unit_names)
        title = "most likely unit (not itself a possible model)"
    elif view is EnsembleView.ENTROPY:
        im = ax.imshow(_flat(ensemble.entropy())[cells].T, cmap="viridis", vmin=0.0, vmax=np.log2(n_units), **image)
        _colorbar(im, ax, label="entropy (bits)")
        title = "information entropy (0 = all realizations agree)"
    elif view is EnsembleView.PROBABILITY:
        u = unit_index(ensemble, unit)
        im = ax.imshow(_flat(ensemble.probability(u))[cells].T, cmap="magma", vmin=0.0, vmax=1.0, **image)
        _colorbar(im, ax, label="probability")
        title = f"probability of {ensemble.unit_names[u]}"
    else:
        k = int(ensemble.cardinality().max())
        im = ax.imshow(_flat(ensemble.cardinality())[cells].T, cmap=plt.get_cmap("YlOrRd", k),
                       vmin=0.5, vmax=k + 0.5, **image)
        _colorbar(im, ax, ticks=range(1, k + 1), label="number of units")
        title = "number of different units per cell"

    if show_nominal_boundaries:
        nominal = _nominal_section(ensemble, _AXIS[axis], index)
        if nominal is not None:
            xs, ys = _section_coordinates(cells, extent)
            _boundaries(ax, xs, ys, nominal, n_units, colors="white", linewidths=0.8, linestyles="--")
    _finish_section(ax, axis, extent, f"{axis.upper()} slice @ index {index}, {n} realizations:\n{title}")
    finish_figure(fig, own, show)
    return fig, ax


def plot_unit_boundaries_2D(
        ensemble: StructuralModelEnsemble,
        *,
        axis: Axis = "y",
        index: Optional[int] = None,
        max_realizations: Optional[int] = None,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Spaghetti plot: the unit boundaries of every kept realization on a section (thin grey),
    the nominal model (black) and the medoid realization (red), over the most likely unit.

    Args:
        max_realizations: Draw at most this many realizations (the first ones; they are a
            random sample). Empty: all kept realizations.
    """
    _require_realizations(ensemble)
    if not ensemble.members:
        raise ValueError("The ensemble keeps no realizations (size limit reached at the start).")
    cells, index, extent = _section_cells(ensemble, axis, index)
    xs, ys = _section_coordinates(cells, extent)
    n_units = len(ensemble.unit_names)
    fig, ax, own = figure_and_axes(ax, figsize=(10, 6))
    cmap, norm = _unit_cmap(ensemble)
    ax.imshow(_flat(ensemble.most_likely_unit())[cells].T, origin="lower", extent=extent, cmap=cmap, norm=norm,
              interpolation="nearest", alpha=0.35)

    count = len(ensemble.members) if max_realizations is None else min(max_realizations, len(ensemble.members))
    alpha = float(np.clip(5.0 / max(count, 1), 0.05, 0.6))
    for k in range(count):
        _boundaries(ax, xs, ys, _flat(ensemble.member(k))[cells], n_units, colors="0.2", linewidths=0.4,
                    alpha=alpha)
    medoid = ensemble.member_realizations.index(ensemble.medoid_realization())
    _boundaries(ax, xs, ys, _flat(ensemble.member(medoid))[cells], n_units, colors="tab:red", linewidths=1.5)
    nominal = _nominal_section(ensemble, _AXIS[axis], index)
    if nominal is not None:
        _boundaries(ax, xs, ys, nominal, n_units, colors="black", linewidths=1.2, linestyles="--")

    handles = [plt.Line2D([0], [0], color="0.2", lw=0.8, label=f"realizations ({count})"),
               plt.Line2D([0], [0], color="tab:red", lw=1.5, label="medoid realization")]
    if nominal is not None:
        handles.append(plt.Line2D([0], [0], color="black", lw=1.2, ls="--", label="nominal model"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    _finish_section(ax, axis, extent, f"{axis.upper()} slice @ index {index}: unit boundaries")
    finish_figure(fig, own, show)
    return fig, ax


def plot_convergence_and_volumes(ensemble: StructuralModelEnsemble, show: bool = True) -> plt.Figure:
    """
    Left: mean entropy against the number of realizations (it levels off once there are
    enough realizations). Right: volume of each unit over the realizations (box plot),
    with the nominal model's volume.
    """
    _require_realizations(ensemble)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5))
    convergence = ensemble.run.convergence_table()
    left.plot(convergence["n"], convergence["mean_entropy"], color="tab:blue")
    left.set_xlabel("number of realizations")
    left.set_ylabel("mean entropy (bits)")
    left.set_title("Convergence")

    scalars = ensemble.run.scalars_table()
    names = ensemble.unit_names
    volumes = [scalars[VOLUME_PREFIX + name].to_numpy() for name in names]
    boxes = right.boxplot(volumes, patch_artist=True, showfliers=True)
    for patch, color in zip(boxes["boxes"], ensemble.unit_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    nominal = nominal_volumes(ensemble)
    if nominal is not None:
        right.scatter(np.arange(1, len(names) + 1), nominal, marker="D", color="black", zorder=3,
                      label="nominal model")
        right.legend(fontsize=8)
    right.set_xticks(np.arange(1, len(names) + 1), names, rotation=30, ha="right")
    right.set_ylabel("volume")
    right.set_title(f"Volume per unit ({ensemble.n_realizations} realizations)")
    finish_figure(fig, True, show)
    return fig


def nominal_volumes(ensemble: StructuralModelEnsemble) -> Optional[np.ndarray]:
    """Volume of each unit in the nominal model, or None if it was not kept."""
    if ensemble.nominal is None:
        return None
    frame = ensemble.nominal.structural_frame
    lith = _flat(frame.lith_block).astype(np.int64)
    if isinstance(frame.grid, OctreeGrid):
        weights = np.prod(frame.grid.cell_size(frame.cells.level), axis=1)
    else:
        weights = np.full(lith.shape, float(np.prod(frame.grid.spacing)))
    return np.bincount(lith, weights=weights, minlength=len(ensemble.unit_names))


# --- 3D ------------------------------------------------------------------------------------

def _cell_mesh(ensemble: StructuralModelEnsemble) -> pv.DataSet:
    """The ensemble's cells as a PyVista mesh, cell order = flattened per-cell arrays."""
    grid = ensemble.grid
    if isinstance(grid, OctreeGrid):
        return _octree_hexahedra(grid, ensemble.cells)
    mesh = pv.ImageData(dimensions=np.array(grid.resolution) + 1, spacing=grid.spacing,
                        origin=np.array(grid.extent[0::2], dtype=float))
    return mesh


def _cell_values(ensemble: StructuralModelEnsemble, values: np.ndarray) -> np.ndarray:
    """Per-cell values in the cell order of :func:`_cell_mesh` (ImageData runs x fastest)."""
    if isinstance(ensemble.grid, OctreeGrid):
        return _flat(values)
    return np.asarray(values).ravel(order="F")


def uncertainty_mesh(
        ensemble: StructuralModelEnsemble,
        view: EnsembleView,
        *,
        unit: Optional[Union[str, int]] = None,
        entropy_threshold: float = 0.5,
        probability_levels: Sequence[float] = (0.1, 0.5, 0.9),
) -> Tuple[pv.DataSet, str, str]:
    """
    What :func:`plot_ensemble_3D` shows: the mesh, the name of its data array and a title.
    Entropy: the cells with at least ``entropy_threshold`` bits. Probability: the surfaces
    of equal probability of ``unit`` at ``probability_levels``.
    """
    view = EnsembleView(view)
    if view not in (EnsembleView.ENTROPY, EnsembleView.PROBABILITY):
        raise ValueError("In 3D the ensemble shows the entropy or the probability of a unit.")
    mesh = _cell_mesh(ensemble)
    n = ensemble.n_realizations
    if view is EnsembleView.ENTROPY:
        name = "entropy (bits)"
        mesh.cell_data[name] = _cell_values(ensemble, ensemble.entropy())
        return (mesh.threshold(entropy_threshold, scalars=name), name,
                f"Cells with entropy >= {entropy_threshold:g} bits ({n} realizations)")
    u = unit_index(ensemble, unit)
    name = f"probability of {ensemble.unit_names[u]}"
    mesh.cell_data[name] = _cell_values(ensemble, ensemble.probability(u))
    if isinstance(ensemble.grid, OctreeGrid):
        # octree hexahedra have their own corner points; merge shared corners so values blend between cells
        mesh = mesh.clean()
    surfaces = mesh.cell_data_to_point_data().contour(isosurfaces=list(probability_levels), scalars=name)
    return (surfaces, name, f"Surfaces of equal probability of {ensemble.unit_names[u]} "
                            f"({', '.join(f'{p:g}' for p in probability_levels)}; {n} realizations)")


#: Colours of the probability surfaces, from the lowest level (outer shell) to the highest (core).
_LEVEL_COLORS = ("#f6c445", "#e8743b", "#9b1d5c", "#3b0f70")


def _level_styles(n: int) -> list:
    """(colour, opacity) per probability level, lowest first."""
    colors = [_LEVEL_COLORS[round(i * (len(_LEVEL_COLORS) - 1) / max(n - 1, 1))] for i in range(n)]
    opacities = np.linspace(0.25, 0.85, n) if n > 1 else [0.6]
    return list(zip(colors, opacities))


def plot_ensemble_3D(
        ensemble: StructuralModelEnsemble,
        view: EnsembleView = EnsembleView.ENTROPY,
        *,
        unit: Optional[Union[str, int]] = None,
        entropy_threshold: float = 0.5,
        probability_levels: Sequence[float] = (0.1, 0.5, 0.9),
        show_nominal_surfaces: bool = True,
        off_screen: bool = False,
        show: bool = True,
) -> pv.Plotter:
    """
    3D view of the ensemble's uncertainty.

    Args:
        view: ``entropy``: the cells with an entropy of at least ``entropy_threshold``
            bits (the uncertain zones). ``probability of a unit``: surfaces of equal
            probability of ``unit`` at ``probability_levels`` (e.g. 0.1 / 0.5 / 0.9: the
            unit lies inside the 0.9 surface in at least 90 % of the realizations).
        unit: Name (or id) of the unit, for the probability.
        show_nominal_surfaces: Add the nominal model's surfaces for orientation (if the
            nominal model was computed with surface meshes).
        off_screen, show: As in ``plot_structural_model_3D``.
    """
    view = EnsembleView(view)
    _require_realizations(ensemble)
    shown, scalars, title = uncertainty_mesh(ensemble, view, unit=unit, entropy_threshold=entropy_threshold,
                                             probability_levels=probability_levels)
    pv.global_theme.allow_empty_mesh = True
    plotter = pv.Plotter(off_screen=off_screen)
    if view is EnsembleView.ENTROPY:
        plotter.add_mesh(shown, scalars=scalars, cmap="viridis", clim=(0.0, np.log2(len(ensemble.unit_names))))
    else:
        # one surface per level, each with its own colour and opacity: the outer (low) levels
        # light and transparent, the inner (high) levels dark and opaque, so the nested shells stay readable
        levels = sorted(probability_levels)
        for level, (color, opacity) in zip(levels, _level_styles(len(levels))):
            surface, _, _ = uncertainty_mesh(ensemble, view, unit=unit, probability_levels=(level,))
            if surface.n_points:
                plotter.add_mesh(surface, color=color, opacity=opacity, smooth_shading=True)
        plotter.add_legend([(f"probability {level:g}", color) for level, (color, _) in
                            zip(levels, _level_styles(len(levels)))], bcolor="white", face="rectangle",
                           loc="lower left", size=(0.25, 0.14))

    if show_nominal_surfaces and ensemble.nominal is not None:
        for group in ensemble.nominal.structural_frame.structural_groups:
            for element in group.structural_elements:
                if GeoMeshType.MASKED in element.vertices and GeoMeshType.MASKED in element.edges:
                    plotter.add_mesh(pv.PolyData(element.vertices[GeoMeshType.MASKED],
                                                 np.insert(element.edges[GeoMeshType.MASKED], 0, 3, axis=1).ravel()),
                                     color=element.color, opacity=0.25)
    outline = _cell_mesh(ensemble).outline()
    plotter.add_mesh(outline, color="black")
    plotter.add_title(title, font_size=10)
    plotter.show_bounds(bounds=outline.bounds, location="furthest", grid=True)
    if show:
        plotter.show()
    return plotter


# --- report --------------------------------------------------------------------------------

def _spread_text(spread, kind) -> str:
    if spread is None:
        return "fixed"
    if isinstance(spread, (int, float)):
        return f"{spread:g}°" if kind is UncertaintyKind.ORIENTATIONS else f"{spread:g}"
    return (f"horizontal {spread.horizontal:g}, vertical {spread.vertical:g}, "
            f"{str(spread.correlation).replace('_', ' ')}")


def volume_table(ensemble: StructuralModelEnsemble) -> pd.DataFrame:
    """Volume of each unit over the realizations: mean, standard deviation, P10, P50, P90, nominal."""
    scalars = ensemble.run.scalars_table()
    rows = []
    nominal = nominal_volumes(ensemble)
    for i, name in enumerate(ensemble.unit_names):
        v = scalars[VOLUME_PREFIX + name].to_numpy() if len(scalars) else np.array([np.nan])
        rows.append({"unit": name, "mean": v.mean(), "std": v.std(), "P10": np.percentile(v, 10),
                     "P50": np.percentile(v, 50), "P90": np.percentile(v, 90),
                     "nominal": np.nan if nominal is None else nominal[i]})
    return pd.DataFrame(rows)


def convergence_change(ensemble: StructuralModelEnsemble, last_share: float = 0.2) -> Optional[float]:
    """
    Relative change of the mean entropy over the last ``last_share`` of the realizations;
    None with fewer than 10 realizations. Small values (a few percent) mean more
    realizations would hardly change the statistics.
    """
    values = ensemble.run.convergence_table()
    if len(values) < 10:
        return None
    h = values["mean_entropy"].to_numpy()
    start = h[int(len(h) * (1.0 - last_share)) - 1]
    return float(abs(h[-1] - start) / h[-1]) if h[-1] > 0 else 0.0


def detailed_report(ensemble: StructuralModelEnsemble) -> str:
    """Everything about the ensemble as text: setup, runs, failures, statistics, volumes, storage."""
    setup, lines = ensemble.run.setup, []
    grid = ensemble.grid
    lines.append("STRUCTURAL MODEL ENSEMBLE")
    lines.append(f"Grid: {type(grid).__name__}, extent {tuple(grid.extent)}; "
                 f"{ensemble.counts.shape[0]} cells in the ensemble.")
    lines.append(f"Units: {', '.join(ensemble.unit_names)}")
    lines.append("")
    lines.append(f"SETUP: {setup.n_realizations} realizations requested, master seed {setup.master_seed}.")
    if setup.workflow_steps:
        lines.append(f"Workflow: {' -> '.join(setup.workflow_steps)}")
    for item in setup.inputs:
        lines.append(f"- {item.input}.{item.path} ({item.kind.value}): {_spread_text(item.spread, item.kind)}")
    lines.append("")
    lines.append("RUNS")
    lines.append(ensemble.run.report().summary_text())
    lines.append("")
    if ensemble.n_realizations:
        lines.append("UNCERTAINTY")
        entropy = _flat(ensemble.entropy())
        volumes = _flat(ensemble.cell_volumes())
        lines.append(f"Mean entropy: {ensemble.mean_entropy():.3f} bits "
                     f"(at most {np.log2(len(ensemble.unit_names)):.2f} bits with {len(ensemble.unit_names)} units).")
        lines.append(f"Share of the model where realizations disagree (entropy > 0): "
                     f"{volumes[entropy > 0].sum() / volumes.sum():.1%}.")
        change = convergence_change(ensemble)
        if change is None:
            lines.append("Convergence: fewer than 10 realizations, not assessed.")
        else:
            verdict = "levelled off" if change < 0.02 else "still changing: more realizations would help"
            lines.append(f"Convergence: the mean entropy changed by {change:.1%} over the last 20 % of the "
                         f"realizations ({verdict}).")
        lines.append(f"Medoid realization (most typical): {ensemble.medoid_realization()}."
                     if ensemble.members else "No realizations kept: no medoid.")
        lines.append("")
        lines.append("VOLUME PER UNIT")
        lines.append(volume_table(ensemble).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        lines.append("")
    size = sum(len(m) for m in ensemble.members) / 1e6
    lines.append(f"STORAGE: {len(ensemble.members)} realizations kept ({size:.1f} MB compressed, limit "
                 f"{ensemble.max_member_mb:g} MB); nominal model {'kept' if ensemble.nominal else 'not kept'}.")
    return "\n".join(lines)
