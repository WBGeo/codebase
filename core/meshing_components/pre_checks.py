"""
Pre-checks shared by the meshing components.
"""

from core.object_components import StructuralModelResults
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid


def pre_check_regular_grid(geomodel_result: StructuralModelResults) -> None:
    """
    Pre-check: meshing needs a structural model computed on a RegularGrid.

    The meshing components read the regular grid's layout (resolution, grid
    coordinates, a lithology block per voxel, marching-cubes surfaces whose
    vertices lie on the grid lines), which a model on an OctreeGrid doesn't
    have. Raises to block the connection rather than fail somewhere inside the
    mesher or, for the structured mesh, silently build an oversized mesh.

    Other geology inputs (the unstructured mesher also takes surfaces read
    from CSV files) have no grid, so there is nothing to check.
    """
    if not isinstance(geomodel_result, StructuralModelResults):
        return
    if isinstance(geomodel_result.structural_frame.grid, OctreeGrid):
        raise ValueError(
            "Meshing does not support structural models computed on an OctreeGrid yet. "
            "Compute the structural model on a RegularGrid for meshing."
        )


def pre_check_octree_grid(geomodel_result: StructuralModelResults) -> None:
    """
    Pre-check: the octree-informed mesh needs a structural model computed on an OctreeGrid.

    Its cell spacing comes from where the octree is refined, which a model on a
    RegularGrid doesn't have. Raises to block the connection.
    """
    frame = geomodel_result.structural_frame
    if not isinstance(frame.grid, OctreeGrid):
        raise ValueError(
            "The octree-informed mesh needs a structural model computed on an OctreeGrid. "
            "Use the other meshing components for models on a RegularGrid."
        )
    if frame.cells is None or frame.lith_block is None:
        raise ValueError("The structural model has not been computed yet (no octree cells or lithology).")
