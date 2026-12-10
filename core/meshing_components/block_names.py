"""
Names of the element blocks of a mesh (MeshResults.block_names).

Every mesher names its blocks so that custom simulation files can refer to
them by name instead of by position, which changes with the mesh settings:

- volume blocks: the rock unit (formation, fault damage zone, "basement");
- 2D fault blocks: the fault;
- wells "well_1", "well_2", ... in input order; sources "source_1", ...;
- the six boundary blocks of an unstructured mesh: "boundary_xmin", ...;
- anything else: "block_<position>_<cell type>".

Names are unique (GOLEM refuses two blocks with the same name), have no spaces
(MOOSE splits ``block = '...'`` at spaces) and at most 32 characters (the
Exodus name length). A unit or fault split into several blocks gets a suffix:
"fault", "fault_2", ...
"""
import logging
import re
from typing import List, Mapping, Optional, Sequence

import meshio
import numpy as np

logger = logging.getLogger(__name__)

MAX_BLOCK_NAME_LENGTH = 32


def sanitize_block_name(name: str) -> str:
    """A name usable as an Exodus/MOOSE block name: spaces and special characters become "_"."""
    cleaned = re.sub(r"[^A-Za-z0-9_.\-]+", "_", str(name).strip()).strip("_")
    return (cleaned or "block")[:MAX_BLOCK_NAME_LENGTH]


def unique_block_names(names: Sequence[str]) -> List[str]:
    """Sanitised names, made unique with a suffix (_2, _3, ...) where needed."""
    result: List[str] = []
    used = set()
    for name in names:
        base = sanitize_block_name(name)
        candidate, k = base, 2
        while candidate in used:
            suffix = f"_{k}"
            candidate = base[:MAX_BLOCK_NAME_LENGTH - len(suffix)] + suffix
            k += 1
        if candidate != base:
            logger.debug("Block name %r already used; using %r", base, candidate)
        used.add(candidate)
        result.append(candidate)
    return result


def default_block_name(index: int, block: meshio.CellBlock) -> str:
    """Name for a block nothing else names (1-based position, as in the Exodus file)."""
    return f"block_{index + 1}_{block.type}"


def mesh_block_names(
        elements: Sequence[meshio.CellBlock],
        block_ids: Optional[Sequence[np.ndarray]],
        geomodel_result=None,
        other_names: Optional[Mapping[int, str]] = None,
) -> List[str]:
    """
    One unique name per element block.

    :param elements: the mesh's element blocks.
    :param block_ids: cell_data["block_id"]: the lithology id of each block's cells (-1 for blocks that are
        not rock, e.g. faults or wells), or None.
    :param geomodel_result: the structural model the mesh was made from; names the volume blocks after its
        rock units (StructuralFrame.lithology_units). Without it, volume blocks are named "lithology_<id>".
    :param other_names: names of the non-rock blocks by position (faults, wells, boundaries).
    """
    other_names = dict(other_names or {})
    unit_names = {}
    frame = getattr(geomodel_result, "structural_frame", None)
    if frame is not None:
        unit_names = {unit.id: unit.name for unit in frame.lithology_units()}
    names = []
    for index, block in enumerate(elements):
        lithology = None
        if block_ids is not None and index < len(block_ids) and len(block_ids[index]):
            lithology = int(np.asarray(block_ids[index])[0])
        if lithology is not None and lithology >= 0:
            names.append(unit_names.get(lithology, f"lithology_{lithology}"))
        elif index in other_names and other_names[index]:
            names.append(other_names[index])
        else:
            names.append(default_block_name(index, block))
    return unique_block_names(names)


def block_name_ids(block_names: Optional[Sequence[str]], n_blocks: Optional[int] = None) -> dict:
    """{name: 1-based Exodus block id} for the first n_blocks blocks (the ones written to the Exodus file)."""
    if not block_names:
        return {}
    names = list(block_names) if n_blocks is None else list(block_names)[:n_blocks]
    return {name: index + 1 for index, name in enumerate(names)}
