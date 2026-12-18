import json

import meshio
import numpy as np
import pytest
from pydantic_core import to_jsonable_python

from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
    SfepyCustomBuilder,
    map_mat_id_to_lithology,
)


def _valid_input_text(mesh_results):
    """A minimal, syntactically-plausible SfePy-input-file-shaped text that
    references every real group on mesh_results -- enough for
    SfepyCustomBuilder's static validation to accept."""
    valid = map_mat_id_to_lithology(mesh_results)
    lines = "\n".join(f"    'Omega{m}': 'cells of group {m}'," for m in valid)
    return f"regions = {{\n{lines}\n}}\n"


# -----------------------------------------------------------------------------
# Construction
# -----------------------------------------------------------------------------

def test_construction_basic(model1_implicit_mesh, model1_structural_result):
    builder = SfepyCustomBuilder(
        input_file_contents=_valid_input_text(model1_implicit_mesh),
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
    )
    assert builder.mesh_type == model1_implicit_mesh.mesh_type
    assert builder.mat_id_to_lithology == map_mat_id_to_lithology(model1_implicit_mesh)


def test_construction_without_geomodel_result_is_allowed(model1_implicit_mesh):
    builder = SfepyCustomBuilder(
        input_file_contents=_valid_input_text(model1_implicit_mesh),
        mesh_results=model1_implicit_mesh,
    )
    assert builder.geomodel_result is None


def test_rejects_mesh_with_no_type(model1_implicit_mesh):
    bad_mesh = model1_implicit_mesh.model_copy(update={"mesh_type": None})
    with pytest.raises(ValueError, match="mesh_type is None"):
        SfepyCustomBuilder(input_file_contents=_valid_input_text(model1_implicit_mesh), mesh_results=bad_mesh)


def test_rejects_mesh_with_no_lithology_mapping(model1_implicit_mesh):
    bad_mesh = model1_implicit_mesh.model_copy(update={"cell_data": None})
    with pytest.raises(ValueError, match="no lithology mapping"):
        SfepyCustomBuilder(input_file_contents=_valid_input_text(model1_implicit_mesh), mesh_results=bad_mesh)


def test_rejects_file_referencing_unknown_group(model1_implicit_mesh):
    with pytest.raises(ValueError, match="do not exist"):
        SfepyCustomBuilder(
            input_file_contents="'Omega99': 'cells of group 99',",
            mesh_results=model1_implicit_mesh,
        )


def test_geomodel_soft_check_does_not_raise_for_valid_case(model1_implicit_mesh, model1_structural_result):
    # Doesn't raise even though this checks only logs a warning when the
    # counts look off -- construction must always succeed here.
    builder = SfepyCustomBuilder(
        input_file_contents=_valid_input_text(model1_implicit_mesh),
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
    )
    assert builder is not None


def test_custom_builder_survives_json_roundtrip(model1_implicit_mesh, model1_structural_result):
    """Mirrors test_builder_survives_json_roundtrip for SfepyHydrothermalProblemBuilder:
    input_file_contents is stored as text specifically so it survives the
    real Workbench backend's serialize/reconstruct cycle between component
    executions (a temp file path would not)."""
    builder = SfepyCustomBuilder(
        input_file_contents=_valid_input_text(model1_implicit_mesh),
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
    )
    as_json = json.dumps(to_jsonable_python(builder))
    rebuilt = SfepyCustomBuilder(**json.loads(as_json))

    assert rebuilt.input_file_contents == builder.input_file_contents
    assert rebuilt.mesh_type == builder.mesh_type
    assert rebuilt.mat_id_to_lithology == builder.mat_id_to_lithology


def test_rejects_mesh_with_well_block(model1_implicit_mesh):
    well_block = meshio.CellBlock("line", np.array([[0, 1]]))
    mesh_with_well = model1_implicit_mesh.model_copy(update={
        "elements": list(model1_implicit_mesh.elements) + [well_block],
        "block_names": None,
    })
    with pytest.raises(ValueError, match=r"Unsupported cell type\(s\) detected"):
        SfepyCustomBuilder(
            input_file_contents=_valid_input_text(model1_implicit_mesh), mesh_results=mesh_with_well,
        )


# -----------------------------------------------------------------------------
# Fault zone (opt-in, same mechanism as SfepyHydrothermalProblemBuilder)
# -----------------------------------------------------------------------------

def test_surface_cell_is_not_rejected_as_engineering_object(model1_implicit_mesh):
    """The dimension-based guard rejects lines/vertices, not surface cells."""
    from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
        check_mesh_has_no_engineering_objects,
    )

    surface = meshio.CellBlock("triangle", np.array([[0, 1, 2]]))
    mesh_with_surface = model1_implicit_mesh.model_copy(update={
        "elements": list(model1_implicit_mesh.elements) + [surface],
        "block_names": None,
    })
    check_mesh_has_no_engineering_objects(mesh_with_surface)


# -----------------------------------------------------------------------------
# 'cells of group <name>': rock unit names of the mesh instead of group numbers
# -----------------------------------------------------------------------------

def test_group_names_are_replaced_by_group_numbers(model1_implicit_mesh):
    names = model1_implicit_mesh.block_names
    text = "\n".join(f"    'Omega{m}': 'cells of group {names[m]}'," for m in range(len(names)))
    builder = SfepyCustomBuilder(input_file_contents=text, mesh_results=model1_implicit_mesh)
    assert builder.resolved_input_file_contents() == "\n".join(
        f"    'Omega{m}': 'cells of group {m}'," for m in range(len(names)))
    assert builder.input_file_contents == text  # the user's file itself is kept as written


def test_unknown_group_name_lists_the_rock_units_of_the_mesh(model1_implicit_mesh):
    with pytest.raises(ValueError, match=r"'cells of group sandstone'.*basement, rock1"):
        SfepyCustomBuilder(input_file_contents="'Omega1': 'cells of group sandstone',",
                           mesh_results=model1_implicit_mesh)
    unnamed = model1_implicit_mesh.model_copy(update={"block_names": None})
    with pytest.raises(ValueError, match="use group numbers"):
        SfepyCustomBuilder(input_file_contents="'Omega1': 'cells of group rock1',", mesh_results=unnamed)
