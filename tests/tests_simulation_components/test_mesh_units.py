"""
Rock units and faults stored on meshes (MeshResults.structural_units), so the
simulation builders work from the mesh alone, and the fallbacks for older meshes.
"""
import pytest

from core.meshing_components.mesh_units import (
    damage_zone_faults, faults_without_damage_zones, mesh_extent, mesh_structural_units, rock_unit_names,
    structural_units_from_model,
)
from core.object_components import MeshResults


def test_meshes_carry_the_rock_units_and_faults_of_their_model(model2_zone_structural_result,
                                                               model2_zone_implicit_mesh,
                                                               model2_zone_unstructured_mesh):
    expected = structural_units_from_model(model2_zone_structural_result)
    for mesh in (model2_zone_implicit_mesh, model2_zone_unstructured_mesh):
        assert mesh.structural_units == expected
    assert rock_unit_names(expected) == [(0, "basement"), (1, "rock1"), (2, "rock2"), (3, "rock3"), (4, "rock4"),
                                         (5, "fault_damage_zone")]
    assert damage_zone_faults(expected) == {"fault": "fault_damage_zone"}
    assert expected.faults == ["fault"]
    zone = expected.rock_units[-1]
    assert zone.color is not None and zone.group is None
    assert {unit.group for unit in expected.rock_units[1:5]} == set(expected.groups)


def test_a_fault_without_zone_is_known_even_where_the_mesh_does_not_show_it(model2_implicit_mesh):
    """The implicit mesh has no 2D faults; the stored table still lists the fault (for the 'not considered' warnings)."""
    units = mesh_structural_units(model2_implicit_mesh)
    assert faults_without_damage_zones(units) == ["fault"]


def test_structural_units_survive_a_json_round_trip(model2_zone_implicit_mesh):
    restored = MeshResults.model_validate_json(model2_zone_implicit_mesh.model_dump_json())
    assert restored.structural_units == model2_zone_implicit_mesh.structural_units


def test_older_meshes_fall_back_to_the_model_or_to_the_block_names(model2_zone_structural_result,
                                                                   model2_zone_unstructured_mesh):
    old = model2_zone_unstructured_mesh.model_copy(update={"structural_units": None})
    assert mesh_structural_units(old, model2_zone_structural_result) == model2_zone_unstructured_mesh.structural_units

    from_names = mesh_structural_units(old)
    assert rock_unit_names(from_names) == rock_unit_names(model2_zone_unstructured_mesh.structural_units)
    assert damage_zone_faults(from_names) == {"fault": "fault_damage_zone"}
    assert from_names.faults == ["fault"]  # from the 2D fault block
    assert from_names.groups == [] and all(unit.color is None for unit in from_names.rock_units)

    nameless = old.model_copy(update={"block_names": None})
    assert [name for _, name in rock_unit_names(mesh_structural_units(nameless))][:2] == ["basement", "lithology_1"]


def test_mesh_extent_spans_the_nodes(model2_zone_unstructured_mesh):
    extent = mesh_extent(model2_zone_unstructured_mesh)
    assert extent[0] == pytest.approx(0.0) and extent[5] == pytest.approx(1000.0)
