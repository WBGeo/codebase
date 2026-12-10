"""
Block names of meshes (MeshResults.block_names): rock units, faults, wells, boundaries.
"""
from __future__ import annotations

import warnings

import meshio
import netCDF4
import numpy as np
import pandas as pd
import pytest

from core.meshing_components.block_names import block_name_ids, mesh_block_names, unique_block_names
from core.meshing_components.explicit.unstructured.mesh_data import _unstructured_block_names
from core.meshing_components.implicit.export_implicit import create_implicit_structured_mesh
from core.meshing_components.implicit.octree_informed import create_octree_informed_structured_mesh
from core.meshing_components.mesh_format.exodus.Exo_format import exodus_type_for, export_mesh_results_to_exodus
from core.object_components import InputData_StructuralElements, MeshResults, StructuralModelResults
from core.structural_modeling_components import general
from core.structural_modeling_components.structural_objects.grids.grid_classes import OctreeGrid, RegularGrid


def _layers() -> InputData_StructuralElements:
    xs = np.linspace(0.05, 0.95, 5)
    rows = [{"X": float(x), "Y": float(y), "Z": z, "formation": name}
            for name, z in (("top layer", 0.53), ("bottom", 0.21)) for x in xs for y in xs]
    return InputData_StructuralElements(
        name="layers", mapping_object={"Series": ("top layer", "bottom")}, surface_points=pd.DataFrame(rows),
        orientations=pd.DataFrame([dict(r, G_x=0.0, G_y=0.0, G_z=1.0) for r in rows]))


def _compute(grid) -> StructuralModelResults:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = general.build_structural_frame(input_data_elements=_layers(), grid=grid)
        return general.compute_structural_model(frame, extract_meshes=False, verbose=False)


@pytest.fixture(scope="module")
def regular_result() -> StructuralModelResults:
    return _compute(RegularGrid(extent=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), resolution=(5, 4, 8)))


def _exodus_block_names(mesh: MeshResults) -> list:
    data = export_mesh_results_to_exodus(mesh, type=exodus_type_for(mesh)).getvalue()
    with netCDF4.Dataset("in_memory.e", mode="r", memory=data) as ds:
        rows = ds.variables["eb_names"][:].filled(b" ")
        return [b"".join(row).decode().rstrip("\0 ") for row in rows]


def _expected(mesh: MeshResults, result: StructuralModelResults) -> list:
    units = {unit.id: unit.name for unit in result.structural_frame.lithology_units()}
    return [units[int(ids[0])].replace(" ", "_") for ids in mesh.cell_data["block_id"]]


def test_names_are_sanitised_and_made_unique():
    assert unique_block_names(["rock 1", "fault", "fault", "fault", "", "x" * 40]) == [
        "rock_1", "fault", "fault_2", "fault_3", "block", "x" * 32]
    assert unique_block_names(["y" * 32, "y" * 32]) == ["y" * 32, "y" * 30 + "_2"]


def test_volume_blocks_are_named_after_rock_units_and_others_by_position():
    blocks = [meshio.CellBlock("tetra", np.zeros((1, 4), dtype=int)) for _ in range(2)]
    blocks.append(meshio.CellBlock("line", np.zeros((1, 2), dtype=int)))
    blocks.append(meshio.CellBlock("triangle", np.zeros((1, 3), dtype=int)))
    ids = [np.array([1]), np.array([0]), np.array([-1]), np.array([-1])]
    assert mesh_block_names(blocks, ids, None, {2: "well_1"}) == [
        "lithology_1", "lithology_0", "well_1", "block_4_triangle"]


def test_implicit_mesh_blocks_carry_the_rock_unit_names(regular_result):
    mesh = create_implicit_structured_mesh(geomodel_result=regular_result)
    assert sorted(mesh.block_names) == ["basement", "bottom", "top_layer"]
    assert mesh.block_names == _expected(mesh, regular_result)
    assert _exodus_block_names(mesh) == mesh.block_names


def test_octree_informed_mesh_blocks_carry_the_rock_unit_names():
    result = _compute(OctreeGrid(extent=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), base_resolution=(2, 2, 2), max_level=3))
    mesh = create_octree_informed_structured_mesh(result, n_cells_x=4, n_cells_y=4, n_cells_z=4)
    assert sorted(mesh.block_names) == ["basement", "bottom", "top_layer"]
    assert mesh.block_names == _expected(mesh, result)


def test_unstructured_fault_blocks_are_named_after_their_fault():
    # GMSH physical group of a fault surface = 1000 * (position + 1)
    ref_surface_indices = {"F1#3.12": 4, "F1#4.13": 5, "F2#5.14": 6, 7: 7}
    labels = ["", "", "fault_tag_5000", "fault_tag_6000", "fault_tag_7000", "fault_tag_8000", "well_1",
              "boundary_xmin"]
    assert _unstructured_block_names(labels, ref_surface_indices) == {
        2: "F1", 3: "F1", 4: "F2", 5: "plane_8000", 6: "well_1", 7: "boundary_xmin"}
    # CSV fault surfaces are keyed by file name
    assert _unstructured_block_names(["fault_tag_1000"], {"fault_a.csv": 0}) == {0: "fault_a"}


def test_block_names_must_match_the_blocks_and_be_unique(regular_result):
    mesh = create_implicit_structured_mesh(geomodel_result=regular_result)
    data = mesh.model_dump()
    with pytest.raises(ValueError, match="one name per block"):
        MeshResults(**{**data, "block_names": mesh.block_names[:-1]})
    with pytest.raises(ValueError, match="unique"):
        MeshResults(**{**data, "block_names": [mesh.block_names[0]] * len(mesh.block_names)})


def test_block_names_survive_a_json_round_trip_and_old_meshes_still_load(regular_result):
    mesh = create_implicit_structured_mesh(geomodel_result=regular_result)
    assert MeshResults.model_validate_json(mesh.model_dump_json()).block_names == mesh.block_names
    old = MeshResults.model_validate_json(mesh.model_dump_json(exclude={"block_names"}))
    assert old.block_names is None
    # without names the Exodus file keeps the generic block names
    assert _exodus_block_names(old) == [f"block_{i}_hex8" for i in range(1, len(old.elements) + 1)] \
        or all(name.startswith("block_") for name in _exodus_block_names(old))


def test_block_name_ids_are_one_based_exodus_ids():
    assert block_name_ids(["basement", "rock1", "boundary_xmin"], 2) == {"basement": 1, "rock1": 2}
    assert block_name_ids(None) == {}


def test_meshes_pickled_before_block_names_existed_still_load(regular_result):
    mesh = create_implicit_structured_mesh(geomodel_result=regular_result)
    state = mesh.__getstate__()
    del state["__dict__"]["block_names"]
    old = MeshResults.__new__(MeshResults)
    old.__setstate__(state)
    assert old.block_names is None
