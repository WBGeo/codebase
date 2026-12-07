"""
The rock units and faults behind a mesh (MeshResults.structural_units).

The meshers store them on the mesh, so the simulation builders, their option
forms and Plot Materials work from the mesh alone, without the structural
model. mesh_structural_units() also serves meshes made before the field
existed: from a structural model if one is given, otherwise from the block
names (no colours or groups, and only the faults the mesh shows).
"""
import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DAMAGE_ZONE_SUFFIX = "_damage_zone"


def structural_units_from_model(geomodel_result):
    """The MeshStructuralUnits of a structural model (None without one)."""
    from core.object_components import MeshRockUnit, MeshStructuralUnits
    frame = getattr(geomodel_result, "structural_frame", None)
    if frame is None:
        return None
    zone_fault = {zone.name: zone.fault_name for zone in frame.damage_zones}
    faults = [fault.name for fault in frame.fault_frame.fault_elements] if frame.fault_frame is not None else []
    return MeshStructuralUnits(
        rock_units=[MeshRockUnit(id=unit.id, name=unit.name, color=unit.color, group=unit.group,
                                 fault=zone_fault.get(unit.name))
                    for unit in frame.lithology_units()],
        faults=faults,
        groups=[group.name for group in frame.structural_groups],
    )


def mesh_structural_units(mesh, geomodel_result=None):
    """
    The rock units and faults behind a mesh.

    Read from mesh.structural_units. Meshes made before that field existed fall
    back to geomodel_result (if given), and otherwise to the mesh itself: rock
    units from cell_data["block_id"] and the block names, damage zones by their
    "<fault>_damage_zone" names, faults from the 2D fault blocks.
    """
    from core.object_components import MeshRockUnit, MeshStructuralUnits
    stored = getattr(mesh, "structural_units", None)
    if stored is not None:
        return stored
    from_model = structural_units_from_model(geomodel_result)
    if from_model is not None:
        return from_model

    names = getattr(mesh, "block_names", None) or []
    block_ids = (mesh.cell_data or {}).get("block_id") or []
    units: Dict[int, str] = {}
    for index, ids in enumerate(block_ids):
        if len(ids) == 0 or int(np.asarray(ids)[0]) < 0:
            continue
        lithology = int(np.asarray(ids)[0])
        if lithology not in units:  # the first block of a unit carries its plain name
            units[lithology] = names[index] if index < len(names) else (
                "basement" if lithology == 0 else f"lithology_{lithology}")
    rock_units = [MeshRockUnit(id=lith, name=name,
                               fault=name[:-len(DAMAGE_ZONE_SUFFIX)] if name.endswith(DAMAGE_ZONE_SUFFIX) else None)
                  for lith, name in sorted(units.items())]
    faults = []
    for index, block in enumerate(mesh.elements):
        if getattr(block, "dim", None) == 2 and index < len(names) and not names[index].startswith(
                ("boundary_", "plane_", "surface_", "block_")):
            name = names[index]
            base = re.sub(r"_\d+$", "", name)
            name = base if base in names else name
            if name not in faults:
                faults.append(name)
    for unit in rock_units:
        if unit.fault is not None and unit.fault not in faults:
            faults.append(unit.fault)
    return MeshStructuralUnits(rock_units=rock_units, faults=faults, groups=[])


def rock_unit_names(units) -> List[Tuple[int, str]]:
    """(lithology id, name) of every rock unit, in id order."""
    return [(unit.id, unit.name) for unit in units.rock_units]


def damage_zone_faults(units) -> Dict[str, str]:
    """{fault: name of its damage zone} for the faults that have one."""
    return {unit.fault: unit.name for unit in units.rock_units if unit.fault is not None}


def faults_without_damage_zones(units) -> List[str]:
    """Faults with no damage zone, in model order."""
    with_zone = damage_zone_faults(units)
    return [fault for fault in units.faults if fault not in with_zone]


def mesh_extent(mesh) -> Tuple[float, float, float, float, float, float]:
    """(xmin, xmax, ymin, ymax, zmin, zmax) of the mesh nodes."""
    nodes = np.asarray(mesh.nodes, dtype=float)
    if nodes.ndim != 2 or nodes.shape[0] == 0 or nodes.shape[1] < 3:
        raise ValueError("The mesh needs a nonempty N x 3 node array")
    low, high = nodes[:, :3].min(axis=0), nodes[:, :3].max(axis=0)
    return (float(low[0]), float(high[0]), float(low[1]), float(high[1]), float(low[2]), float(high[2]))
