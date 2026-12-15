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
from matplotlib import patheffects
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyvista as pv
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap

from core.structural_modeling_components.structural_modeling_visualization.structural_modeling_visualization import (
    _axis_centers,
    _octree_hexahedra,
    plot_structural_model_2D,
)
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid
from core.structural_modeling_components.structural_objects.structural_objects import GeoMeshType
from core.uncertainty_components import ensemble_surfaces
from core.uncertainty_components.ensemble_types import StructuralModelEnsemble
from core.uncertainty_components.perturbation import kappa_from_angle_95
from core.uncertainty_components.uncertainty_tags import Distribution, PositionCorrelation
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
    """Lithology id of a unit given by name or id (see ``StructuralModelEnsemble.unit_id``)."""
    return ensemble.unit_id(unit)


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
    path_effects = style.pop("path_effects", None)
    if np.unique(lith_section).size > 1:
        lines = ax.contour(xs, ys, lith_section, levels=np.arange(n_units - 1) + 0.5, **style)
        if path_effects:
            lines.set_path_effects(path_effects)


def _colorbar(image, ax: plt.Axes, **kwargs):
    """Colour bar exactly as tall as the section (sections are drawn to scale, so often flat)."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.1)
    return ax.figure.colorbar(image, cax=cax, **kwargs)


def _nominal_style(dark_background: bool) -> dict:
    """
    Nominal boundaries over a coloured section: a dashed line with a thin halo of the
    opposite colour, so it stays readable where the colours change (light line on the dark
    colour maps of entropy and probability, dark line on the light unit colours).
    """
    line, halo = ("white", "#1a1a1a") if dark_background else ("#1a1a1a", "white")
    return dict(colors=line, linewidths=1.4, linestyles=(0, (4, 2)),
                path_effects=[patheffects.withStroke(linewidth=2.6, foreground=halo, alpha=0.6)])


#: Marker for ``_draw_boundaries``: colour every line like its unit or fault.
BY_UNIT = object()


def _draw_boundaries(ax: plt.Axes, ensemble: StructuralModelEnsemble, which: Union[int, str], axis: Axis,
                     index: int, cells: np.ndarray, extent, **style) -> bool:
    """
    Unit boundaries and faults of one model on a section: of the k-th kept realization
    (``which`` = k) or of the nominal model (``which`` = "nominal").

    Drawn from the model's surfaces where the ensemble kept them (smooth lines, faults
    included), otherwise traced from the lithology block (lines along the cell edges).
    ``colors=BY_UNIT`` gives every line the colour of its unit (or fault).
    Returns False if there is nothing to draw (nominal model not kept).
    """
    by_unit = style.get("colors") is BY_UNIT
    dim = _AXIS[axis]
    if which == "nominal":
        if ensemble.nominal is None:
            return False
        meshes = ensemble_surfaces.surface_meshes(ensemble.nominal, ensemble.surfaces) if ensemble.surfaces else None
        if meshes is None or not ensemble_surfaces.has_any_mesh(meshes):
            meshes, lith = None, _nominal_section(ensemble, dim, index)
    else:
        meshes = ensemble.member_surface_meshes(which)
        lith = None if meshes is not None else _flat(ensemble.member(which))[cells]
    if meshes is not None:
        coordinate = float(_axis_centers(ensemble.grid)[dim][index])
        pieces = [ensemble_surfaces.section_segments(mesh, dim, coordinate) for mesh in meshes]
        if by_unit:
            style["colors"] = [surface.color for surface, piece in zip(ensemble.surfaces, pieces)
                               for _ in range(len(piece))]
        segments = np.concatenate([p for p in pieces if len(p)] or [np.empty((0, 2, 2))])
        ax.add_collection(LineCollection(segments, **style))
    else:
        if by_unit:  # the line between ids i and i + 1 is the boundary of unit i + 1
            style["colors"] = ensemble.unit_colors[1:]
        xs, ys = _section_coordinates(cells, extent)
        _boundaries(ax, xs, ys, lith, len(ensemble.unit_names), **style)
    return True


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
        _draw_boundaries(ax, ensemble, "nominal", axis, index, cells, extent, **_nominal_style(view in (EnsembleView.ENTROPY, EnsembleView.PROBABILITY)))
    _finish_section(ax, axis, extent, f"{axis.upper()} slice @ index {index}, {n} realizations:\n{title}")
    finish_figure(fig, own, show)
    return fig, ax


def plot_unit_boundaries_2D(
        ensemble: StructuralModelEnsemble,
        *,
        axis: Axis = "y",
        index: Optional[int] = None,
        max_realizations: Optional[int] = None,
        show_most_likely_unit: bool = False,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Spaghetti plot: the unit boundaries and faults of every kept realization on a section,
    each in the colour of its unit (or fault), with the nominal model (black, dashed) and
    the medoid realization (red). Smooth lines where the ensemble kept the surfaces,
    otherwise traced from the lithology block.

    Args:
        max_realizations: Draw at most this many realizations (the first ones; they are a
            random sample). Empty: all kept realizations.
        show_most_likely_unit: Show the most likely unit faintly in the background.
    """
    _require_realizations(ensemble)
    if not ensemble.members:
        raise ValueError("The ensemble keeps no realizations (size limit reached at the start).")
    cells, index, extent = _section_cells(ensemble, axis, index)
    fig, ax, own = figure_and_axes(ax, figsize=(10, 6))
    if show_most_likely_unit:
        cmap, norm = _unit_cmap(ensemble)
        ax.imshow(_flat(ensemble.most_likely_unit())[cells].T, origin="lower", extent=extent, cmap=cmap,
                  norm=norm, interpolation="nearest", alpha=0.25)

    count = len(ensemble.members) if max_realizations is None else min(max_realizations, len(ensemble.members))
    alpha = float(np.clip(15.0 / max(count, 1), 0.15, 0.7))
    for k in range(count):
        _draw_boundaries(ax, ensemble, k, axis, index, cells, extent, colors=BY_UNIT, linewidths=0.7, alpha=alpha)
    medoid = ensemble.member_realizations.index(ensemble.medoid_realization())
    _draw_boundaries(ax, ensemble, medoid, axis, index, cells, extent, colors="tab:red", linewidths=1.6)
    nominal = _draw_boundaries(ax, ensemble, "nominal", axis, index, cells, extent, colors="black",
                               linewidths=1.3, linestyles=(0, (4, 2)))

    if ensemble.has_surfaces():
        entries = [(f"{s.name} ({s.kind})", s.color) for s in ensemble.surfaces]
    else:
        entries = [(name, color) for name, color in zip(ensemble.unit_names[1:], ensemble.unit_colors[1:])]
    handles = [plt.Line2D([0], [0], color="black", lw=0, label=rf"$\bf{{Realizations\ ({count})}}$")]
    handles += [plt.Line2D([0], [0], color=color, lw=2, label=label) for label, color in entries]
    handles.append(plt.Line2D([0], [0], color="tab:red", lw=1.6, label="medoid realization"))
    if nominal:
        handles.append(plt.Line2D([0], [0], color="black", lw=1.3, ls=(0, (4, 2)), label="nominal model"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    _finish_section(ax, axis, extent, f"{axis.upper()} slice @ index {index}: unit boundaries" +
                     ("" if ensemble.has_surfaces() else " (traced from the lithology block)"))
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

    names = ensemble.unit_names
    table = ensemble.unit_volumes()
    volumes = [table[name].to_numpy() for name in names]
    boxes = right.boxplot(volumes, patch_artist=True, showfliers=True)
    for patch, color in zip(boxes["boxes"], ensemble.unit_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    nominal = ensemble.nominal_volumes()
    if nominal is not None:
        right.scatter(np.arange(1, len(names) + 1), nominal, marker="D", color="black", zorder=3,
                      label="nominal model")
        right.legend(fontsize=8)
    right.set_xticks(np.arange(1, len(names) + 1), names, rotation=30, ha="right")
    right.set_ylabel("volume")
    right.set_title(f"Volume per unit ({ensemble.n_realizations} realizations)")
    finish_figure(fig, True, show)
    return fig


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
        off_screen: Optional[bool] = None,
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
        off_screen, show: As in ``plot_structural_model_3D``; off_screen None follows ``pyvista.OFF_SCREEN``.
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

def _spread_text(item) -> str:
    """What was done to one input, in words: distribution, what the spread means, correlation."""
    spread = item.spread
    if spread is None:
        return "fixed"
    if item.distribution is Distribution.VON_MISES_FISHER:
        return (f"von Mises-Fisher distribution: 95 % of the perturbed orientations lie within {spread:g}° "
                f"of the original (concentration kappa = {kappa_from_angle_95(spread):.0f})")
    unit = f" {item.unit}" if item.unit else ""
    if isinstance(spread, (int, float)):
        return (f"normal distribution, standard deviation {spread:g}{unit} in X, Y and Z, "
                "every point on its own")
    if spread.correlation is PositionCorrelation.PER_FORMATION:
        # fault input data keeps the fault name in its formation column: one shift per fault
        correlation = "one shift per fault" if "fault" in item.path else "one shift per formation"
    else:
        correlation = "every point on its own"
    return (f"normal distribution, standard deviation {spread.horizontal:g}{unit} horizontally (X, Y) and "
            f"{spread.vertical:g}{unit} vertically (Z), {correlation}")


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
        lines.append(f"- {item.input}.{item.path} ({item.kind.value}): {_spread_text(item)}")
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
        lines.append(ensemble.volume_summary().reset_index().to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        lines.append("")
    surfaces = ("with their surfaces" if ensemble.has_surfaces()
                else "without surfaces (boundaries traced from the lithology block)")
    lines.append(f"STORAGE: {len(ensemble.members)} realizations kept {surfaces} ({ensemble.kept_mb():.1f} MB "
                 f"compressed, limit {ensemble.max_member_mb:g} MB); nominal model "
                 f"{'kept' if ensemble.nominal else 'not kept'}.")
    return "\n".join(lines)
