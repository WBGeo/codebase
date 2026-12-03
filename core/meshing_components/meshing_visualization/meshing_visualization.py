
import logging
import typing
import warnings
from enum import StrEnum
from typing import List

import numpy as np

logger = logging.getLogger(__name__)
import pyvista as pv
from core.object_components import MeshResults, StructuralModelResults
from py_api_wbgeo.nodesapi import wbgeo_component, wbgeo_inspector, InspectorHelper, AnnotatedScriptType
from core import workbench_palette as palette


class MeshStyle(StrEnum):
    """How the mesh is drawn (PyVista style). A StrEnum so the Workbench passes the value."""
    SURFACE = "surface"
    WIREFRAME = "wireframe"
    POINTS = "points"


MeshStyleType = typing.Annotated[
    MeshStyle,
    AnnotatedScriptType(name="MeshStyle", identifier="MeshStyleType",
                        controlled="Select|" + "|".join(s.value for s in MeshStyle), color=palette.PARAMETER),
]


_FALLBACK_COLORS = [
    '#673ab7', '#34a853', '#ea4335', '#fbbc05', '#4285f4',
    '#c4e4fc', '#ffd4d4', '#fff4c2', '#c4f8bd',
    '#f18d00', '#bbdaa4', '#a7cdf2', '#9bbff4', '#4a80f5',
]


def plot_mesh_3d(
    mesh_results: MeshResults,
    geomodel_result: StructuralModelResults,
    style: str = "surface",
    show_plotter: bool = True,
) -> pv.Plotter:
    """
    Plot the mesh for process simulation in 3D.

    Args:
        mesh_results: The mesh to plot.
        geomodel_result: Structural model result providing element labels and colors.
        style: PyVista mesh style ('surface', 'wireframe', or 'points').
        show_plotter: If True, display the interactive plot.

    Returns:
        The configured PyVista Plotter instance.
    """

    warnings.filterwarnings(
        "ignore",
        message="Points is not a float type. This can cause issues when transforming or applying "
                "filters. Casting to ``np.float32``. Disable this by passing "
                "``force_float=False``.",
    )

    frame = geomodel_result.structural_frame

    # -------------------------------------------------
    # BUILD LABELS + COLORS
    # -------------------------------------------------
    # In lithology id order: basement, the formations (oldest first), the fault damage zones.
    labels: List[str] = []
    colors: List[str] = []
    for idx, unit in enumerate(frame.lithology_units()):
        labels.append(unit.name)
        if unit.id == 0:
            colors.append("#808080")
        else:
            colors.append(unit.color if unit.color is not None else _FALLBACK_COLORS[(idx - 1) % len(_FALLBACK_COLORS)])

    # -------------------------------------------------
    # SAFE BLOCK SELECTION
    # Ignore ALL triangle blocks
    # -------------------------------------------------
    n_blocks = mesh_results.mesh.n_blocks

    block_indices = []

    for i in range(n_blocks):

        block = mesh_results.mesh[i]

        if block is None:
            continue

        skip_block = False

        # -------------------------------------------------
        # Skip PolyData triangle surfaces
        # -------------------------------------------------
        if isinstance(block, pv.PolyData):
            logger.debug("Skipping PolyData block")
            skip_block = True

        # -------------------------------------------------
        # Skip blocks containing only triangle cells
        # -------------------------------------------------
        else:

            try:
                cell_types = np.unique(block.celltypes)


                # VTK_TRIANGLE = 5
                if len(cell_types) == 1 and cell_types[0] == 5:
                    skip_block = True

            except Exception:
                pass

        if skip_block:
            continue

        block_indices.append(i)

    # -------------------------------------------------
    # PLOTTING
    # -------------------------------------------------
    plotter = pv.Plotter(off_screen=not show_plotter)

    # The rock unit of each mesh block is its block_id (the block order does not follow the
    # lithology ids, e.g. a damage zone between formations or a formation split by a fault).
    block_ids = (mesh_results.cell_data or {}).get("block_id")

    def unit_of_block(i: int) -> int:
        if block_ids is not None and i < len(block_ids) and len(block_ids[i]):
            values = np.unique(np.asarray(block_ids[i]))
            if len(values) == 1 and values[0] >= 0:
                return int(values[0])
        return i

    def label_and_color(unit: int):
        label = labels[unit] if unit < len(labels) else f"Block {unit}"
        color = colors[unit] if unit < len(colors) else _FALLBACK_COLORS[unit % len(_FALLBACK_COLORS)]
        return label, color

    plotted_units: List[int] = []

    for i in block_indices:

        block = mesh_results.mesh[i]

        if block is None:
            continue

        unit = unit_of_block(i)
        plotter.add_mesh(
            block,
            show_edges=True,
            style=style,
            color=label_and_color(unit)[1],
        )

        if unit not in plotted_units:
            plotted_units.append(unit)

    # -------------------------------------------------
    # LEGEND
    # -------------------------------------------------
    legend_entries = [list(label_and_color(unit)) for unit in sorted(plotted_units, reverse=True)]

    if legend_entries:

        plotter.add_legend(
            legend_entries,
            size=(0.13, 0.13),
            loc="lower right",
            face="circle",
        )

    # -------------------------------------------------
    # VIEW SETTINGS
    # -------------------------------------------------
    plotter.show_bounds(grid=True)

    plotter.camera.view_angle = 30.0
    plotter.camera.azimuth = 25.0
    plotter.camera.elevation = -15.0

    if show_plotter:
        plotter.show()

    return plotter

@wbgeo_component(identifier='wbgeo::inspect_mesh_3d',
                 title='Plot Mesh in 3D',
                 description='3D view of the mesh, coloured by geological unit. style: surface, wireframe '
                             '(element edges only) or points (nodes only).')
@wbgeo_inspector()
async def inspect_implicit_mesh_3d(
    mesh_results: MeshResults, _inspector: InspectorHelper, style: MeshStyleType = MeshStyle.SURFACE.value):
  # load structural_model_result from the execution trace
  structural_model_result = await (await _inspector.trace(StructuralModelResults)).get_value()
  # and call the render function with both the mesh_results and the object from our trace
  plot_mesh_3d(mesh_results, structural_model_result, MeshStyle(style).value, True)
