import json
import math

import meshio
import numpy as np
import pytest
from pydantic_core import to_jsonable_python

from core.object_components import MeshResults, MeshType
from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
    SfepyHydrothermalProblemBuilder,
    RockUnitProperties,
    FluidProperties,
    LINEAR_SOLVERS,
    check_mesh_has_known_type,
    check_mesh_has_lithology_mapping,
    enumerate_rock_units,
    map_mat_id_to_lithology,
    extract_referenced_groups,
    check_custom_sfepy_regions,
    check_mesh_has_no_engineering_objects,
    lithology_to_group_idx,
)


# -----------------------------------------------------------------------------
# RockUnitProperties / FluidProperties -- pure math
# -----------------------------------------------------------------------------

def test_rock_unit_properties_effective_conductivity_blends_solid_and_fluid():
    fluid = FluidProperties(k_fluid=0.6)
    rock = RockUnitProperties(name="rock1", porosity=0.2, k_solid=2.5)
    assert rock.effective_conductivity(fluid) == pytest.approx(0.2 * 0.6 + 0.8 * 2.5)


def test_rock_unit_properties_zero_porosity_reduces_to_solid_values():
    fluid = FluidProperties(k_fluid=0.6, rho_c_fluid=4.186e6)
    rock = RockUnitProperties(name="dry_rock", porosity=0.0, k_solid=3.1, rho_c_solid=2.1e6)
    assert rock.effective_conductivity(fluid) == pytest.approx(3.1)
    assert rock.effective_heat_capacity(fluid) == pytest.approx(2.1e6)


# -----------------------------------------------------------------------------
# enumerate_rock_units
# -----------------------------------------------------------------------------

def test_enumerate_rock_units_includes_basement_and_real_lithologies(model1_structural_result):
    units = enumerate_rock_units(model1_structural_result)
    names_by_id = dict(units)
    assert names_by_id[0] == "basement"
    assert set(names_by_id.values()) == {"basement", "rock1", "rock2"}
    # ids must be a contiguous 0..N-1 range
    assert sorted(names_by_id.keys()) == list(range(len(units)))


# -----------------------------------------------------------------------------
# check_mesh_has_known_type / check_mesh_has_lithology_mapping (pre-checks)
# -----------------------------------------------------------------------------

def test_check_mesh_has_known_type_passes_for_real_mesh(model1_implicit_mesh):
    check_mesh_has_known_type(model1_implicit_mesh)  # must not raise


def test_check_mesh_has_known_type_raises_for_none(model1_implicit_mesh):
    bad_mesh = model1_implicit_mesh.model_copy(update={"mesh_type": None})
    with pytest.raises(ValueError, match="mesh_type is None"):
        check_mesh_has_known_type(bad_mesh)


def test_check_mesh_has_lithology_mapping_passes_for_real_mesh(model1_implicit_mesh):
    check_mesh_has_lithology_mapping(model1_implicit_mesh)  # must not raise


def test_check_mesh_has_lithology_mapping_raises_when_missing(model1_implicit_mesh):
    bad_mesh = model1_implicit_mesh.model_copy(update={"cell_data": None})
    with pytest.raises(ValueError, match="no lithology mapping"):
        check_mesh_has_lithology_mapping(bad_mesh)


def test_map_mat_id_to_lithology_drops_non_volume_sentinel_blocks(model1_implicit_mesh, model1_structural_result):
    # -1 is meshing's sentinel for a non-volume block (fault surface, well,
    # source, boundary/"extended" surface) -- must be dropped, not raise
    # and not show up as a "lithology".
    block_ids = list(model1_implicit_mesh.cell_data["block_id"])
    block_ids.append(np.full(5, -1, dtype=np.int64))
    extra_block = model1_implicit_mesh.elements[0].__class__(
        model1_implicit_mesh.elements[0].type,
        model1_implicit_mesh.elements[0].data[:5],
    )
    mesh_with_extra_block = model1_implicit_mesh.model_copy(update={
        "elements": list(model1_implicit_mesh.elements) + [extra_block],
        "block_names": None,
        "cell_data": {"block_id": block_ids},
    })
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=mesh_with_extra_block, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert -1 not in builder.mat_id_to_lithology.values()
    # the appended sentinel block's mat_id (last index) must not be a key
    assert (len(mesh_with_extra_block.elements) - 1) not in builder.mat_id_to_lithology


def test_map_mat_id_to_lithology_standalone_matches_builder(model1_implicit_mesh, model1_structural_result):
    """The refactor extracting map_mat_id_to_lithology out of the builder
    must not change what it computes."""
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert map_mat_id_to_lithology(model1_implicit_mesh) == builder.mat_id_to_lithology


# -----------------------------------------------------------------------------
# extract_referenced_groups / check_custom_sfepy_regions (SfepyCustomBuilder's
# static validation)
# -----------------------------------------------------------------------------

def test_extract_referenced_groups_finds_all_matches():
    text = "'Omega0': 'cells of group 0',\n'Omega5': 'cells of group 5',"
    assert extract_referenced_groups(text) == {0, 5}


def test_extract_referenced_groups_empty_for_no_matches():
    assert extract_referenced_groups("no regions here at all") == set()


def test_extract_referenced_groups_works_for_define_style_file():
    # SfePy's alternative input-file style: a define() function instead of
    # a module-level `regions = {...}` dict -- the text-regex approach must
    # work for this style too, unlike an exec()-then-read-the-`regions`-
    # attribute approach, which would find nothing (no top-level `regions`
    # name exists in a define()-style file).
    text = '''
def define():
    regions = {
        'Omega0': 'cells of group 0',
        'Omega1': 'cells of group 1',
    }
    return locals()
'''
    assert extract_referenced_groups(text) == {0, 1}


def test_check_custom_sfepy_regions_passes_for_matching_groups(model1_implicit_mesh):
    valid = map_mat_id_to_lithology(model1_implicit_mesh)
    text = "\n".join(f"'Omega{m}': 'cells of group {m}'," for m in valid)
    check_custom_sfepy_regions(text, model1_implicit_mesh)  # must not raise


def test_check_custom_sfepy_regions_raises_for_unknown_group(model1_implicit_mesh):
    text = "'Omega99': 'cells of group 99',"
    with pytest.raises(ValueError, match="do not exist"):
        check_custom_sfepy_regions(text, model1_implicit_mesh)


def test_check_custom_sfepy_regions_does_not_raise_for_unused_group(model1_implicit_mesh):
    # Referencing only a subset of the mesh's valid groups is a soft
    # (logged) signal, not an error -- may be intentional.
    valid = map_mat_id_to_lithology(model1_implicit_mesh)
    some_group = next(iter(valid))
    text = f"'Omega{some_group}': 'cells of group {some_group}',"
    check_custom_sfepy_regions(text, model1_implicit_mesh)  # must not raise


# -----------------------------------------------------------------------------
# check_mesh_has_no_engineering_objects (pre-check)
# -----------------------------------------------------------------------------

def test_check_mesh_has_no_engineering_objects_passes_for_real_mesh(model1_implicit_mesh):
    check_mesh_has_no_engineering_objects(model1_implicit_mesh)  # must not raise


def test_check_mesh_has_no_engineering_objects_raises_for_well(model1_implicit_mesh):
    well_block = meshio.CellBlock("line", np.array([[0, 1]]))
    mesh_with_well = model1_implicit_mesh.model_copy(update={
        "elements": list(model1_implicit_mesh.elements) + [well_block],
        "block_names": None,
    })
    with pytest.raises(ValueError, match=r"Unsupported cell type\(s\) detected"):
        check_mesh_has_no_engineering_objects(mesh_with_well)


def test_check_mesh_has_no_engineering_objects_raises_for_source(model1_implicit_mesh):
    source_block = meshio.CellBlock("vertex", np.array([[0]]))
    mesh_with_source = model1_implicit_mesh.model_copy(update={
        "elements": list(model1_implicit_mesh.elements) + [source_block],
        "block_names": None,
    })
    with pytest.raises(ValueError, match=r"Unsupported cell type\(s\) detected"):
        check_mesh_has_no_engineering_objects(mesh_with_source)


# -----------------------------------------------------------------------------
# SfepyHydrothermalProblemBuilder construction
# -----------------------------------------------------------------------------

def test_builder_construction_basic(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert builder.mesh_type == MeshType.IMPLICIT
    assert set(builder.rock_properties.keys()) == {"basement", "rock1", "rock2"}
    assert set(builder.mat_id_to_lithology.values()) == {0, 1, 2}
    assert builder.has_damage_zones is False
    assert builder.end_time is not None and builder.end_time > 0
    assert builder.fluid == FluidProperties()


def test_builder_fills_defaults_for_unspecified_rock_units(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        rock_properties={"rock1": RockUnitProperties(name="rock1", porosity=0.3)},
        linear_solver="iterative",
    )
    assert builder.rock_properties["rock1"].porosity == pytest.approx(0.3)
    # basement/rock2 not specified -> filled with RockUnitProperties(name=...) defaults
    assert builder.rock_properties["basement"].porosity == pytest.approx(RockUnitProperties(name="basement").porosity)


def test_builder_invalid_linear_solver_raises(model1_implicit_mesh, model1_structural_result):
    with pytest.raises(ValueError, match="linear_solver"):
        SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
            linear_solver="not_a_real_solver",
        )


def test_builder_accepts_all_linear_solvers(monkeypatch, model1_implicit_mesh, model1_structural_result):
    import core.simulation_components.simulation_packages.sfepy.sfepy_model_builder as builder_module

    # Test solver selection independently of optional PETSc installation.
    original_find_spec = builder_module.importlib.util.find_spec
    monkeypatch.setattr(
        builder_module.importlib.util, "find_spec",
        lambda name: object() if name == "petsc4py" else original_find_spec(name),
    )
    for solver in LINEAR_SOLVERS:
        builder = SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
            linear_solver=solver,
        )
        assert builder.linear_solver == solver


def test_builder_rejects_mesh_with_no_type(model1_implicit_mesh, model1_structural_result):
    bad_mesh = model1_implicit_mesh.model_copy(update={"mesh_type": None})
    with pytest.raises(ValueError, match="mesh_type is None"):
        SfepyHydrothermalProblemBuilder(mesh_results=bad_mesh, geomodel_result=model1_structural_result, linear_solver="iterative")


def test_builder_rejects_mesh_with_no_lithology_mapping(model1_implicit_mesh, model1_structural_result):
    bad_mesh = model1_implicit_mesh.model_copy(update={"cell_data": None})
    with pytest.raises(ValueError, match="no lithology mapping"):
        SfepyHydrothermalProblemBuilder(mesh_results=bad_mesh, geomodel_result=model1_structural_result, linear_solver="iterative")


def test_builder_survives_json_roundtrip(model1_implicit_mesh, model1_structural_result):
    """
    Mimics exactly what the real Workbench backend does to every @wbgeo_type
    value between component executions (see examples/pydantic_nodesapi_simulation.py's
    copy_fn): serialize via pydantic_core.to_jsonable_python + json.dumps,
    then reconstruct via Cls(**json.loads(...)). Derived/private attributes
    (rock_units, mat_id_to_lithology, ...) are computed in __post_init__, not
    stored as dataclass fields, so this also verifies they survive being
    dropped from the JSON and recomputed on the other side.
    """
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result, end_time=5e9,
        linear_solver="iterative",
    )
    as_json = json.dumps(to_jsonable_python(builder))
    rebuilt = SfepyHydrothermalProblemBuilder(**json.loads(as_json))

    assert rebuilt.mesh_type == builder.mesh_type
    assert rebuilt.rock_units == builder.rock_units
    assert rebuilt.mat_id_to_lithology == builder.mat_id_to_lithology
    assert rebuilt.rock_properties.keys() == builder.rock_properties.keys()
    assert rebuilt.end_time == pytest.approx(builder.end_time)


def test_default_diffusion_timescale_is_positive_and_finite(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert math.isfinite(builder.end_time)
    assert builder.end_time > 0


def test_explicit_end_time_is_not_overridden(model1_implicit_mesh, model1_structural_result):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result, end_time=1234.5,
        linear_solver="iterative",
    )
    assert builder.end_time == pytest.approx(1234.5)


def test_default_end_time_is_offset_by_start_time(model1_implicit_mesh, model1_structural_result):
    base = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    shifted = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        start_time=100.0, linear_solver="iterative",
    )
    assert shifted.end_time == pytest.approx(base.end_time + 100.0)


def test_end_time_before_start_time_raises(model1_implicit_mesh, model1_structural_result):
    with pytest.raises(ValueError, match="end_time must be greater than start_time"):
        SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
            start_time=10.0, end_time=5.0, linear_solver="iterative",
        )


@pytest.mark.parametrize("initial_temperature, expected", [(None, "T_initial = None"), (25.0, "T_initial = 25.0")])
def test_heat_input_file_initial_temperature(
    model1_implicit_mesh, model1_structural_result, tmp_path, initial_temperature, expected,
):
    """None keeps the linear t_bottom -> t_top profile; a number gives a constant
    initial temperature (same semantics as GolemHydrothermalProblemBuilder)."""
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        initial_temperature=initial_temperature, include_flow=False, linear_solver="iterative",
    )
    out_path = str(tmp_path / "heat.py")
    builder.build_heat_input_file(out_path, str(tmp_path / "velocity.npz"))
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert expected in content

    namespace = {}
    exec(content[content.index("def ic_temp"):content.index("functions = {")], {"np": np}, namespace)
    coor = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 50.0], [0.0, 0.0, 100.0]])
    values = namespace["ic_temp"](coor)
    if initial_temperature is None:
        np.testing.assert_allclose(values, [builder.t_bottom, 0.5 * (builder.t_bottom + builder.t_top), builder.t_top])
    else:
        np.testing.assert_allclose(values, [25.0, 25.0, 25.0])


# -----------------------------------------------------------------------------
# compute_cell_materials
# -----------------------------------------------------------------------------

def test_compute_cell_materials_only_uses_lithology_names(
    model1_implicit_mesh, model1_structural_result
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    materials = builder.compute_cell_materials()
    total_cells = sum(len(mat_id_block.data) for mat_id_block in
                      [model1_implicit_mesh.elements[i] for i in builder.mat_id_to_lithology])
    assert len(materials) == total_cells
    assert set(np.unique(materials).tolist()) <= {"basement", "rock1", "rock2"}


# -----------------------------------------------------------------------------
# Generated SfePy input files -- text is syntactically valid + references
# the right regions, without actually invoking sfepy-run.
# -----------------------------------------------------------------------------

def test_build_pressure_input_file_is_valid_python_and_references_all_lithologies(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    out_path = str(tmp_path / "pressure.py")
    builder.build_pressure_input_file(out_path)
    content = open(out_path).read()
    compile(content, out_path, "exec")  # raises SyntaxError if malformed

    for mat_id in builder.mat_id_to_lithology:
        assert f"Omega{mat_id}" in content
    assert "Gamma_Top" in content
    assert "Gamma_Bottom" in content
    assert "Omega_fault" not in content  # no fault zone active


def test_build_heat_input_file_pure_conduction_is_valid_python(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        include_flow=False,
        linear_solver="iterative",
    )
    out_path = str(tmp_path / "heat.py")
    builder.build_heat_input_file(out_path)
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert "dw_advect_div_free" not in content  # include_flow=False -> no advection term


def test_build_pressure_input_file_direct_solver_uses_scipy_direct(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        linear_solver="direct",
    )
    out_path = str(tmp_path / "pressure.py")
    builder.build_pressure_input_file(out_path)
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert "ls.scipy_direct" in content
    assert "ls.scipy_iterative" not in content


def test_build_heat_input_file_with_flow_requires_velocity_path(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        include_flow=True,
        linear_solver="iterative",
    )
    with pytest.raises(ValueError, match="velocity_npz_path"):
        builder.build_heat_input_file(str(tmp_path / "heat.py"))

    out_path = str(tmp_path / "heat.py")
    builder.build_heat_input_file(out_path, velocity_npz_path="dummy_velocity.npz")
    content = open(out_path).read()
    compile(content, out_path, "exec")
    assert "dw_advect_div_free" in content
    assert "dummy_velocity.npz" in content


# ---------------------------------------------------------------------------
# Octree-informed structured mesh (structural model on an OctreeGrid)
# ---------------------------------------------------------------------------

def test_octree_informed_mesh_takes_the_implicit_hexahedral_path(model1_octree_structural_result,
                                                                 model1_octree_informed_mesh):
    from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import MESH_TYPE_CODES
    assert model1_octree_informed_mesh.mesh_type == MeshType.OCTREE_INFORMED
    assert MESH_TYPE_CODES[MeshType.OCTREE_INFORMED] == "imp"
    builder = SfepyHydrothermalProblemBuilder(mesh_results=model1_octree_informed_mesh,
                                         geomodel_result=model1_octree_structural_result,
                                         rock_properties={}, fluid=FluidProperties(), include_flow=False, num_steps=1, linear_solver="iterative")
    assert not builder.has_damage_zones
    assert len(builder.compute_cell_materials()) == 6 * 6 * 6


def test_damage_zone_on_an_octree_model_is_a_block_of_the_octree_informed_mesh(
        model2_octree_zone_structural_result, model2_octree_zone_informed_mesh):
    """A damage zone on an OctreeGrid model becomes its own block of the octree-informed mesh,
    and SfePy treats it as a rock unit of its own."""
    zone = model2_octree_zone_structural_result.structural_frame.get_damage_zone("fault")
    builder = SfepyHydrothermalProblemBuilder(mesh_results=model2_octree_zone_informed_mesh,
                                         geomodel_result=model2_octree_zone_structural_result, rock_properties={},
                                         fluid=FluidProperties(), include_flow=False, num_steps=1, linear_solver="iterative")
    assert builder.has_damage_zones
    assert [m for m, lith in builder.mat_id_to_lithology.items() if lith == zone.id]
    materials = builder.compute_cell_materials()
    assert 0 < (materials == zone.name).sum() < len(materials)


def test_petsc_solver_fails_early_when_petsc4py_missing(
    monkeypatch, model1_implicit_mesh, model1_structural_result,
):
    import core.simulation_components.simulation_packages.sfepy.sfepy_model_builder as builder_module

    original_find_spec = builder_module.importlib.util.find_spec
    monkeypatch.setattr(
        builder_module.importlib.util, "find_spec",
        lambda name: None if name == "petsc4py" else original_find_spec(name),
    )
    with pytest.raises(ImportError, match="linear_solver='petsc' requires petsc4py"):
        SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh,
            geomodel_result=model1_structural_result,
            linear_solver="petsc",
        )


def test_petsc_missing_dependency_fails_early(monkeypatch, model1_implicit_mesh, model1_structural_result):
    import core.simulation_components.simulation_packages.sfepy.sfepy_model_builder as builder_module

    original_find_spec = builder_module.importlib.util.find_spec
    monkeypatch.setattr(
        builder_module.importlib.util, "find_spec",
        lambda name: None if name == "petsc4py" else original_find_spec(name),
    )
    with pytest.raises(ImportError, match="petsc4py"):
        SfepyHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh,
            geomodel_result=model1_structural_result,
        )


# -----------------------------------------------------------------------------
# Fault damage zones: rock units of their own; faults without one are not considered
# -----------------------------------------------------------------------------
def test_damage_zone_is_a_rock_unit_with_its_own_region_and_properties(
    model2_zone_structural_result, model2_zone_implicit_mesh
):
    zone = model2_zone_structural_result.structural_frame.get_damage_zone("fault")
    props = RockUnitProperties(name=zone.name, permeability=1e-19, porosity=0.02)
    builder = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_zone_implicit_mesh, geomodel_result=model2_zone_structural_result,
        rock_properties={zone.name: props}, linear_solver="iterative",
    )
    assert builder.has_damage_zones
    assert zone.name in dict(builder.rock_units).values()
    assert builder.rock_properties[zone.name].permeability == 1e-19
    zone_mat_ids = [m for m, lith in builder.mat_id_to_lithology.items() if lith == zone.id]
    assert len(zone_mat_ids) == 1
    assert f"    'Omega{zone_mat_ids[0]}': 'cells of group {zone_mat_ids[0]}'," in builder._region_lines()
    assert zone.name in set(builder.compute_cell_materials().tolist())
    assert not any("fault" in line and "Omega_fault" in line for line in builder._region_lines())


def test_damage_zones_get_the_robust_pressure_solver(model2_zone_structural_result, model2_zone_implicit_mesh,
                                                     model2_implicit_mesh, model2_faulted_structural_result):
    with_zone = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_zone_implicit_mesh, geomodel_result=model2_zone_structural_result,
        linear_solver="iterative")
    without = SfepyHydrothermalProblemBuilder(
        mesh_results=model2_implicit_mesh, geomodel_result=model2_faulted_structural_result,
        linear_solver="iterative")
    with_zone.linear_solver = without.linear_solver = "petsc"  # the solver text only, no petsc4py needed
    assert "gamg" in with_zone._solver_blocks("pressure")[1]
    assert "gamg" not in without._solver_blocks("pressure")[1]


def test_faults_without_a_damage_zone_are_named_as_not_considered(
    model2_implicit_mesh, model2_faulted_structural_result, model2_zone_structural_result, caplog
):
    from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import faults_without_damage_zones
    assert faults_without_damage_zones(model2_faulted_structural_result) == ["fault"]
    assert faults_without_damage_zones(model2_zone_structural_result) == []
    with caplog.at_level("WARNING"):
        SfepyHydrothermalProblemBuilder(mesh_results=model2_implicit_mesh,
                                        geomodel_result=model2_faulted_structural_result, linear_solver="iterative")
    assert "fault" in caplog.text and "NOT considered" in caplog.text
