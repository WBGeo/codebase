"""
Fault damage zones: the cells around a fault surface become a lithology of their own.

A fault with a damage zone (``StructuralFrame.set_fault_damage_zone``) turns
every cell within ``margin`` of its surface, on either side, into the lithology
``<fault>_damage_zone``, but only in the groups the fault cuts: a cell counts
if the group of its lithology is cut by the fault
(``group_idx >= fault_activity[fault]``); the basement counts as cut unless the
fault is set to end at it (``StructuralFrame.set_fault_cuts_basement``). The zone
therefore reaches up to the base of the youngest group the fault doesn't cut, on
both sides of the fault, and ends flat there (and, for a fault that does not cut
the basement, at the top of the basement).

The distance is the exact distance to the fault's extended surface (which
reaches beyond the model), so the zone has no rounded ends at the model
boundary. Where the zones of two faults overlap, the cell goes to the zone of
the nearest fault.

The zones are applied after the lithology of the formations is known; the
surface meshes of the formations are extracted from that lithology, so the
formations keep their own surfaces through the zones.
"""
from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
import pyvista as pv

from core.structural_modeling_components.structural_objects.structural_objects import (
    DamageZone,
    FaultElement,
    FaultMeshType,
    StructuralFrame,
)

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.integer]


def assign_damage_zone_ids(frame: StructuralFrame) -> None:
    """
    Give every damage zone its lithology id: after the ids of the formations,
    in the order of ``frame.damage_zones``.

    The formations must have their ids already (they get them when the
    lithology is computed). Zones come after them so no formation id changes.
    """
    formation_ids = [elem.id for group in frame.structural_groups for elem in group.structural_elements
                     if elem.id is not None]
    first = max(formation_ids, default=0) + 1
    for offset, zone in enumerate(frame.damage_zones):
        zone.set_id(first + offset)


def fault_surface(fault: FaultElement) -> pv.PolyData:
    """
    The surface the damage zone of ``fault`` is measured from: its extended
    mesh (reaching beyond the model), or its unmasked mesh if there is no
    extended one.

    Raises:
        ValueError: The fault has no surface mesh (the fault model was not computed).
    """
    for mesh_type in (FaultMeshType.EXTENDED, FaultMeshType.UNMASKED):
        if mesh_type in fault.vertices and len(fault.vertices[mesh_type]):
            vertices, faces = fault.get_mesh(mesh_type)
            faces = np.asarray(faces, dtype=np.int64)
            return pv.PolyData(np.asarray(vertices, dtype=np.float64),
                               np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
    raise ValueError(f"Fault '{fault.name}' has no surface mesh. Compute the fault model first.")


def distance_to_surface(surface: pv.PolyData, points: FloatArray) -> FloatArray:
    """Unsigned distance of each point to the surface, shape ``(n_points,)``."""
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64)
    signed = pv.PolyData(np.asarray(points, dtype=np.float64)).compute_implicit_distance(surface)
    return np.abs(np.asarray(signed["implicit_distance"], dtype=np.float64))


def zone_distance(frame: StructuralFrame, zone: DamageZone, points: FloatArray, pad: float = 0.0) -> FloatArray:
    """
    Distance of each point to the surface of the zone's fault, shape ``(n_points,)``.

    Exact for points within ``margin + pad`` of the surface's bounding box;
    every other point lies beyond the zone and gets ``2 * (margin + pad) + 1``
    without computing its distance. Use ``pad`` of a few cells where the
    distance is interpolated (surface extraction), so the cells next to the
    zone boundary have exact values.

    Raises:
        ValueError: The zone's fault is not in the fault frame or has no surface mesh.
    """
    fault = frame.fault_frame.get_element_by_name(zone.fault_name) if frame.fault_frame is not None else None
    if fault is None:
        raise ValueError(f"Damage zone '{zone.name}': fault '{zone.fault_name}' is not in the fault frame.")
    surface = fault_surface(fault)
    points = np.asarray(points, dtype=np.float64)
    reach = zone.margin + pad
    lo = np.asarray(surface.bounds[0::2]) - reach
    hi = np.asarray(surface.bounds[1::2]) + reach
    near = np.all((points >= lo) & (points <= hi), axis=1)
    distance = np.full(len(points), 2.0 * reach + 1.0)
    distance[near] = distance_to_surface(surface, points[near])
    return distance


def lithology_group_index(frame: StructuralFrame, lith: IntArray) -> IntArray:
    """
    Group index (0 = youngest) of each lithology value, in ``fault_activity``'s
    convention. Basement and ids of no formation take the oldest group's index,
    so they count as cut by every fault.
    """
    oldest = len(frame.structural_groups) - 1
    group_of_id = {elem.id: group_idx for group_idx, group in enumerate(frame.structural_groups)
                   for elem in group.structural_elements if elem.id is not None}
    values, inverse = np.unique(np.asarray(lith), return_inverse=True)
    groups = np.array([group_of_id.get(int(v), oldest) for v in values], dtype=np.int64)
    return groups[inverse].reshape(np.shape(lith))


def apply_damage_zones(frame: StructuralFrame, lith: IntArray, points: FloatArray) -> IntArray:
    """
    The lithology with the damage zones applied.

    Args:
        frame: Structural frame with formation ids set, the fault frame and the
            damage zones.
        lith: Lithology of the formations at ``points``, shape ``(n_points,)``.
        points: Coordinates, shape ``(n_points, 3)``.

    Returns:
        A copy of ``lith`` where every point inside a damage zone has the zone's id.
    """
    lith = np.asarray(lith)
    if not frame.damage_zones:
        return lith.copy()
    if frame.fault_frame is None or frame.fault_activity is None:
        raise ValueError("The frame has damage zones but no fault frame.")
    assign_damage_zone_ids(frame)

    points = np.asarray(points, dtype=np.float64)
    group_idx = lithology_group_index(frame, lith)
    best_distance = np.full(len(lith), np.inf)
    zone_id = np.zeros(len(lith), dtype=lith.dtype)
    for zone in frame.damage_zones:
        # Only points in groups the fault cuts can be in the zone; the basement (id 0)
        # only if the fault cuts it.
        cut = group_idx >= frame.fault_activity[zone.fault_name]
        if not frame.fault_cuts_basement(zone.fault_name):
            cut &= lith != 0
        candidates = np.flatnonzero(cut)
        distance = zone_distance(frame, zone, points[candidates])
        take = (distance <= zone.margin) & (distance < best_distance[candidates])
        best_distance[candidates[take]] = distance[take]
        zone_id[candidates[take]] = zone.id
        logger.debug("Damage zone %s: %d cells within %g of fault %s.",
                     zone.name, int(np.count_nonzero(zone_id == zone.id)), zone.margin, zone.fault_name)

    return np.where(zone_id > 0, zone_id, lith)
