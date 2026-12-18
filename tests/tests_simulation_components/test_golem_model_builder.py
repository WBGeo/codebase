import numpy as np
import pytest
from meshio import CellBlock

import core.simulation_components.simulation_packages.golem.golem_model_builder as golem_builder
from core.object_components import MeshType
from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
    RockUnitProperties,
    SfepyHydrothermalProblemBuilder,
)
from core.simulation_components.simulation_packages.golem.golem_model_builder import (
    GolemCustomBuilder,
    GolemFaultProperties,
    GolemHydrothermalProblemBuilder,
    GolemSimpleReservoirBuilder,
)
from core.simulation_components.simulation_packages.golem.golem_run import (
    validate_golem_input,
)


def _boundary_triangle():
    return CellBlock("triangle", np.array([[0, 1, 2]], dtype=int))


def _synthetic_hydrothermal_unstructured_mesh(base_mesh, *, with_fault=True):
    """Synthetic mesh valid for GolemHydrothermalProblemBuilder.

    Hydrothermal GOLEM accepts only exported 3D rock blocks and 2D fault
    blocks. In particular it must not contain the 1D well block that belongs
    to the simple-reservoir benchmark layout. The final six triangle blocks
    represent WBGeo's exterior boundaries and are excluded from materials.
    """
    nodes = np.asarray(base_mesh.nodes)
    if len(nodes) < 4:
        pytest.skip("base mesh fixture does not contain enough nodes")

    material_blocks = [
        CellBlock("tetra", np.array([[0, 1, 2, 3]], dtype=int)),
    ]
    block_ids = [np.array([0], dtype=int)]

    if with_fault:
        material_blocks.append(
            CellBlock("triangle", np.array([[0, 1, 2]], dtype=int))
        )
        block_ids.append(np.array([-1], dtype=int))

    boundaries = [_boundary_triangle() for _ in range(6)]
    block_ids.extend([np.array([-1], dtype=int) for _ in range(6)])

    return base_mesh.model_copy(
        update={
            "mesh_type": MeshType.UNSTRUCTURED,
            "elements": material_blocks + boundaries,
            "block_names": None,
            "cell_data": {"block_id": block_ids},
        }
    )


def _synthetic_unstructured_mesh(base_mesh, *, include_geological_fault=False):
    """Small synthetic material layout used without invoking Gmsh.

    Ordering matches GolemSimpleReservoirBuilder's documented contract:
    3D volume(s), optional geological fault(s), two synthetic fractures,
    one well, then six exterior-boundary blocks.
    """
    nodes = np.asarray(base_mesh.nodes)
    if len(nodes) < 4:
        pytest.skip("base mesh fixture does not contain enough nodes")

    material_blocks = [
        CellBlock("tetra", np.array([[0, 1, 2, 3]], dtype=int)),
    ]
    block_ids = [np.array([0], dtype=int)]

    if include_geological_fault:
        material_blocks.append(
            CellBlock("triangle", np.array([[0, 1, 2]], dtype=int))
        )
        block_ids.append(np.array([-1], dtype=int))

    # Two internally-created fracture planes.
    material_blocks.extend([
        CellBlock("triangle", np.array([[0, 1, 2]], dtype=int)),
        CellBlock("triangle", np.array([[0, 2, 3]], dtype=int)),
        CellBlock("line", np.array([[0, 1]], dtype=int)),
    ])
    block_ids.extend([
        np.array([-1], dtype=int),
        np.array([-1], dtype=int),
        np.array([-1], dtype=int),
    ])

    boundaries = [_boundary_triangle() for _ in range(6)]
    block_ids.extend([np.array([-1], dtype=int) for _ in range(6)])

    return base_mesh.model_copy(
        update={
            "mesh_type": MeshType.UNSTRUCTURED,
            "elements": material_blocks + boundaries,
            "block_names": None,
            "cell_data": {"block_id": block_ids},
        }
    )


def _assert_default_petsc_settings(
    generated, *, coupled_split, pressure_split, temperature_rtol
):
    """Check the emitted PETSc option names and values for each field split."""
    preconditioning = generated.split("[Preconditioning]", 1)[1].split(
        "[Executioner]", 1
    )[0]
    # Hydrothermal uses legacy [./name]/[../] syntax; the reservoir uses
    # [name]/[]. Normalize these known generated block delimiters.
    preconditioning = preconditioning.replace("[./", "[").replace("[../]", "[]")

    def split_body(name):
        return preconditioning.split(f"[{name}]", 1)[1].split("[]", 1)[0]

    coupled = split_body(coupled_split)
    assert "petsc_options = '-snes_ksp_ew'" in coupled
    assert (
        "petsc_options_iname = '-ksp_type -ksp_rtol -ksp_max_it "
        "-snes_type -snes_linesearch_type -snes_atol -snes_stol -snes_max_it'"
    ) in coupled
    assert (
        "petsc_options_value = 'fgmres 1.0e-12 50 newtonls basic 1.0e-08 0 100'"
    ) in coupled

    pressure = split_body(pressure_split)
    assert "petsc_options_iname = '-ksp_type -pc_type -pc_hypre_type'" in pressure
    assert "petsc_options_value = 'preonly hypre boomeramg'" in pressure

    temperature = split_body("T")
    assert (
        "petsc_options_iname = '-ksp_type -pc_type -sub_pc_type "
        "-sub_pc_factor_levels -ksp_rtol -ksp_max_it'"
    ) in temperature
    assert (
        f"petsc_options_value = 'fgmres asm ilu 1 {temperature_rtol} 500'"
    ) in temperature


def _assert_default_nonlinear_settings(executioner):
    # The MOOSE nonlinear controls must agree with the PETSc SNES absolute
    # tolerance (1e-8, see NL_ABS_TOL) and maximum iteration count.
    settings = {line.strip() for line in executioner.splitlines()}
    assert "nl_abs_tol = 1e-08" in settings
    assert "nl_rel_tol = 1e-08" in settings
    assert "nl_max_its = 100" in settings


# -----------------------------------------------------------------------------
# GolemCustomBuilder -- text handling only, no GOLEM/Docker
# -----------------------------------------------------------------------------

def test_custom_golem_builder_rejects_missing_mesh_placeholder(model1_implicit_mesh):
    with pytest.raises(ValueError, match="GOLEM_MESH_FILE"):
        GolemCustomBuilder(
            input_file_contents="[Mesh]\n[]\n[Outputs]\n[]\n",
            mesh_results=model1_implicit_mesh,
        )


def test_custom_golem_builder_rejects_unknown_mesh_type(model1_implicit_mesh):
    mesh = model1_implicit_mesh.model_copy(update={"mesh_type": None})
    content = (
        "[Mesh]\n"
        "  type = FileMeshGenerator\n"
        "  file = ${GOLEM_MESH_FILE}\n"
        "[]\n"
        "[Outputs]\n[]\n"
    )
    with pytest.raises(ValueError, match="implicit, octree_informed, structured, unstructured"):
        GolemCustomBuilder(input_file_contents=content, mesh_results=mesh)


def test_custom_golem_builder_updates_existing_residual_flag(
    model1_implicit_mesh, tmp_path
):
    content = _custom_golem_input("${GOLEM_MESH_FILE}").replace(
        "[Outputs]\n[]", "[Outputs]\n  print_linear_residuals = true\n[]")
    builder = GolemCustomBuilder(
        input_file_contents=content,
        mesh_results=model1_implicit_mesh,
        print_linear_residuals=False,
    )
    path = tmp_path / "custom.i"
    builder.build_input_file(str(path))
    generated = path.read_text()

    assert "print_linear_residuals = false" in generated
    assert generated.count("print_linear_residuals") == 1


def test_custom_golem_builder_injects_residual_flag_into_outputs(
    model1_implicit_mesh, tmp_path
):
    content = _custom_golem_input("${GOLEM_MESH_FILE}")
    builder = GolemCustomBuilder(
        input_file_contents=content,
        mesh_results=model1_implicit_mesh,
        print_linear_residuals=True,
    )
    path = tmp_path / "custom.i"
    builder.build_input_file(str(path))
    generated = path.read_text()

    assert "[Outputs]\n  print_linear_residuals = true" in generated


# -----------------------------------------------------------------------------
# GolemHydrothermalProblemBuilder -- generated MOOSE text, no solve
# -----------------------------------------------------------------------------

def test_hydrothermal_builder_generates_valid_input(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        end_time=246.0,
        num_steps=2,
    )
    path = tmp_path / "hydro.i"
    builder.build_input_file(str(path))
    generated = path.read_text()

    # Step size is derived, so end_time, dt and num_steps can't disagree.
    assert builder.dt == pytest.approx(123.0)
    assert "dt = 123.0" in generated
    assert "end_time = 246.0" in generated
    assert "num_steps = 2" in generated

    # Important top-level structure and mesh placeholder.
    for block in (
        "[Mesh]",
        "[Variables]",
        "[Kernels]",
        "[BCs]",
        "[Materials]",
        "[Executioner]",
        "[Outputs]",
    ):
        assert block in generated
    assert "file = ${GOLEM_MESH_FILE}" in generated

    # Current default IC behaviour: boundary-consistent parsed functions.
    assert "[initial_pressure]" in generated
    assert "[initial_temperature]" in generated
    assert "type = FunctionIC" in generated

    # Implicit meshes use the same solver strategy as explicit ones.
    _assert_default_petsc_settings(
        generated, coupled_split="pT", pressure_split="p", temperature_rtol="1.0e-04"
    )

    # Test the validator on a real builder product.
    validate_golem_input(
        generated, model1_implicit_mesh, model1_implicit_mesh.mesh_type
    )


def test_hydrothermal_builder_time_defaults_match_sfepy(
    model1_implicit_mesh, model1_structural_result
):
    """Same time-control names and defaults as the SfePy hydrothermal builder:
    end_time=None resolves to the model's diffusion timescale."""
    golem = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
    )
    sfepy = SfepyHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        linear_solver="iterative",
    )
    assert golem.start_time == sfepy.start_time == 0.0
    assert golem.num_steps == sfepy.num_steps == 3
    assert golem.end_time == pytest.approx(sfepy.end_time)
    assert golem.dt == pytest.approx(golem.end_time / 3)
    assert golem.print_linear_residuals is sfepy.print_linear_residuals is False


def test_hydrothermal_builder_rejects_end_time_before_start_time(
    model1_implicit_mesh, model1_structural_result
):
    with pytest.raises(ValueError, match="end_time must be greater than start_time"):
        GolemHydrothermalProblemBuilder(
            mesh_results=model1_implicit_mesh,
            geomodel_result=model1_structural_result,
            start_time=10.0,
            end_time=5.0,
        )


def test_hydrothermal_builder_uses_constant_initial_conditions_when_requested(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        initial_pressure=12.5,
        initial_temperature=34.5,
    )
    path = tmp_path / "constant_ic.i"
    builder.build_input_file(str(path))
    generated = path.read_text()

    assert "initial_condition = 12.5" in generated
    assert "initial_condition = 34.5" in generated
    assert "[initial_pressure]" not in generated
    assert "[initial_temperature]" not in generated


def test_hydrothermal_builder_structured_mesh_uses_robust_explicit_solver_settings(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    structured_mesh = model1_implicit_mesh.model_copy(
        update={"mesh_type": MeshType.STRUCTURED}
    )
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=structured_mesh,
        geomodel_result=model1_structural_result,
    )
    path = tmp_path / "structured.i"
    builder.build_input_file(str(path))
    generated = path.read_text()

    _assert_default_petsc_settings(
        generated, coupled_split="pT", pressure_split="p", temperature_rtol="1.0e-04"
    )


@pytest.mark.parametrize("mesh_type", [MeshType.IMPLICIT, MeshType.STRUCTURED])
def test_hydrothermal_builder_executioner_has_absolute_tolerance_and_dtmin(
    model1_implicit_mesh, model1_structural_result, tmp_path, mesh_type
):
    """Check the current nonlinear convergence controls and lower dt bound.

    The absolute tolerance permits convergence near steady state; dtmin
    bounds the reduction in timestep size after a failed solve.
    """
    mesh = model1_implicit_mesh.model_copy(update={"mesh_type": mesh_type})
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=mesh,
        geomodel_result=model1_structural_result,
        end_time=3000.0,
        num_steps=3,
    )
    path = tmp_path / "executioner.i"
    builder.build_input_file(str(path))
    generated = path.read_text()
    executioner = generated.split("[Executioner]", 1)[1].split("[]", 1)[0]

    _assert_default_nonlinear_settings(executioner)
    assert "dt = 1000.0" in executioner
    assert "dtmin = 1.0" in executioner


def test_hydrothermal_builder_fault_blocks_require_fault_properties(
    model1_implicit_mesh, model1_structural_result
):
    mesh = _synthetic_hydrothermal_unstructured_mesh(
        model1_implicit_mesh, with_fault=True
    )

    # For GolemHydrothermalProblemBuilder the two synthetic triangles above are
    # simply exported 2D fault blocks too, so every exported 2D block needs a
    # fault-properties entry/template.
    with pytest.raises(ValueError, match="fault_properties was not supplied"):
        GolemHydrothermalProblemBuilder(
            mesh_results=mesh,
            geomodel_result=model1_structural_result,
        )


def test_hydrothermal_builder_fault_input_uses_frac_and_supg(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    mesh = _synthetic_hydrothermal_unstructured_mesh(
        model1_implicit_mesh, with_fault=True
    )
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=mesh,
        geomodel_result=model1_structural_result,
        fault_properties=GolemFaultProperties(name="fault", aperture=0.02),
    )
    path = tmp_path / "faulted.i"
    builder.build_input_file(str(path))
    generated = path.read_text()

    assert "material_type = FRAC" in generated
    assert "fracture_aperture_uo" in generated
    assert "type = GolemMaterialTHSUPG" in generated
    assert "type = GolemKernelTimeTSUPG" in generated
    assert "type = GolemKernelTHSUPG" in generated


# -----------------------------------------------------------------------------
# GolemSimpleReservoirBuilder -- mock Gmsh/mesh creation completely
# -----------------------------------------------------------------------------

def test_simple_reservoir_builder_scales_classifies_and_generates_input_without_meshing(
    monkeypatch, model1_implicit_mesh, model1_structural_result, tmp_path
):
    fake_mesh = _synthetic_unstructured_mesh(
        model1_implicit_mesh, include_geological_fault=True
    )
    received = {}

    def fake_create_unstructured_mesh_data(**kwargs):
        received.update(kwargs)
        return fake_mesh

    monkeypatch.setattr(
        golem_builder,
        "create_unstructured_mesh_data",
        fake_create_unstructured_mesh_data,
    )

    builder = GolemSimpleReservoirBuilder(
        geomodel_result=model1_structural_result,
        mesh_size=25.0,
        curve_mesh_size=4.0,
        time_sequence=[10.0, 20.0, 50.0],
    )

    assert builder.mesh_results is fake_mesh
    assert received["mesh_size"] == 25.0
    assert received["curve_mesh_size"] == 4.0
    assert received["extra_planes"] == builder.fracture_planes
    assert received["wells"] == builder.wells

    # Layout: block 1 = volume, block 2 = geological fault,
    # blocks 3/4 = two synthetic fractures, block 5 = well.
    assert builder.volume_blocks == [1]
    assert builder.geological_fault_blocks == [2]
    assert builder.fracture_blocks == [3, 4]
    assert builder.well_blocks == [5]
    assert builder.reservoir_property_blocks == [1, 2]
    assert builder.end_time == 50.0
    assert builder.source_end_time == 50.0

    path = tmp_path / "reservoir.i"
    builder.build_input_file(str(path))
    generated = path.read_text()

    assert "block = '1'" in generated
    assert "[geological_faults]" in generated
    assert "block = '2'" in generated
    assert "block = '3 4'" in generated
    assert "block = '5'" in generated
    assert "time_sequence = '10 20 50'" in generated
    assert "file = ${GOLEM_MESH_FILE}" in generated

    # The same PETSc and MOOSE nonlinear defaults apply to the reservoir,
    # whose coupled/pressure split names and temperature tolerance spelling
    # differ from the hydrothermal input.
    _assert_default_petsc_settings(
        generated, coupled_split="HT", pressure_split="H", temperature_rtol="1e-4"
    )
    executioner = generated.split("[Executioner]", 1)[1].split("[]", 1)[0]
    _assert_default_nonlinear_settings(executioner)

    validate_golem_input(generated, fake_mesh, MeshType.UNSTRUCTURED)

    mesh_recipe_path = tmp_path / "model1_generated_reservoir_mesh.py"
    returned_path = builder.build_mesh_generation_file(
        str(mesh_recipe_path),
        mesh_variable_name="mesh_model1_simple_reservoir",
    )
    assert returned_path == str(mesh_recipe_path)

    mesh_recipe = mesh_recipe_path.read_text()
    assert "reservoir_extent =" in mesh_recipe
    assert "reservoir_fracture_planes = [" in mesh_recipe
    assert "reservoir_wells = [" in mesh_recipe
    assert "reservoir_refinement = Refinement(" in mesh_recipe
    assert "mesh_model1_simple_reservoir = create_unstructured_mesh_data(" in mesh_recipe
    assert "geomodel_result=structural_model_result" in mesh_recipe
    assert "mesh_size=25.0" in mesh_recipe
    assert "curve_mesh_size=4.0" in mesh_recipe

    # The generated recipe itself must be valid Python.
    compile(mesh_recipe, str(mesh_recipe_path), "exec")


@pytest.mark.parametrize(
    "time_sequence, message",
    [
        ([], "at least one"),
        ([0.0, 1.0], "greater than start_time"),
        ([2.0, 1.0], "strictly increasing"),
    ],
)
def test_simple_reservoir_time_control_validation(
    monkeypatch,
    model1_implicit_mesh,
    model1_structural_result,
    time_sequence,
    message,
):
    fake_mesh = _synthetic_unstructured_mesh(model1_implicit_mesh)

    monkeypatch.setattr(
        golem_builder,
        "create_unstructured_mesh_data",
        lambda **kwargs: fake_mesh,
    )

    with pytest.raises(ValueError, match=message):
        GolemSimpleReservoirBuilder(
            geomodel_result=model1_structural_result,
            time_sequence=time_sequence,
        )


def test_simple_reservoir_rejects_nonpositive_physical_input(
    model1_structural_result,
):
    # Validation happens before any mesh generation, so this test cannot invoke Gmsh.
    with pytest.raises(ValueError, match="rock_permeability"):
        GolemSimpleReservoirBuilder(
            geomodel_result=model1_structural_result,
            rock_permeability=0.0,
        )

# -----------------------------------------------------------------------------
# GolemCustomBuilder -- hierarchical mesh placeholders
# -----------------------------------------------------------------------------

def _custom_golem_input(mesh_placeholder):
    return (
        "[Mesh]\n"
        "  type = FileMeshGenerator\n"
        f"  file = {mesh_placeholder}\n"
        "[]\n"
        "[Variables]\n  [pore_pressure]\n  []\n[]\n"
        "[Kernels]\n  [k]\n    variable = pore_pressure\n  []\n[]\n"
        "[Executioner]\n  type = Transient\n[]\n"
        "[Outputs]\n[]\n"
        "[BCs]\n  [dummy]\n    variable = pore_pressure\n    boundary = top\n    value = 0\n  []\n[]\n"
        "[Materials]\n  [m]\n    block = '1 2 3'\n  []\n[]\n"
    )


@pytest.mark.parametrize("materials, message", [
    ("block = '1 2'", "have no material assignment: 3"),
    ("block = '1 2 3 4'", "non-exportable mesh block ids: 4"),
    ("block = '1 2 granite'", "Unknown material block name 'granite'"),
])
def test_custom_golem_file_is_checked_against_the_mesh_when_the_problem_is_built(
    model1_implicit_mesh, materials, message
):
    """A file written for another mesh fails when the problem is built, not after the run started (#13)."""
    content = _custom_golem_input("${GOLEM_MESH_FILE}").replace("block = '1 2 3'", materials)
    with pytest.raises(ValueError, match=message):
        GolemCustomBuilder(input_file_contents=content, mesh_results=model1_implicit_mesh)


def test_custom_golem_file_may_use_the_block_names_of_the_mesh(model1_implicit_mesh):
    names = " ".join(model1_implicit_mesh.block_names)
    content = _custom_golem_input("${GOLEM_MESH_FILE}").replace("block = '1 2 3'", f"block = '{names}'")
    GolemCustomBuilder(input_file_contents=content, mesh_results=model1_implicit_mesh)


def test_custom_golem_builder_rejects_multiple_mesh_sources(model1_implicit_mesh, tmp_path):
    mesh_path = tmp_path / "existing_mesh.exo"
    mesh_path.write_bytes(b"existing-exodus")
    with pytest.raises(ValueError, match="exactly one of mesh_results or mesh_file"):
        GolemCustomBuilder(
            input_file_contents=_custom_golem_input("${GOLEM_MESH_FILE}"),
            mesh_results=model1_implicit_mesh,
            mesh_file=str(mesh_path),
        )


def test_custom_golem_builder_rejects_input_without_mesh_placeholder(model1_implicit_mesh):
    with pytest.raises(ValueError, match=r"must contain \$\{GOLEM_MESH_FILE\}"):
        GolemCustomBuilder(
            input_file_contents=_custom_golem_input("mesh.exo"),
            mesh_results=model1_implicit_mesh,
        )


def test_custom_golem_builder_accepts_external_mesh_file(tmp_path):
    mesh_path = tmp_path / "existing_mesh.exo"
    mesh_path.write_bytes(b"existing-exodus")
    builder = GolemCustomBuilder(
        input_file_contents=_custom_golem_input("${GOLEM_MESH_FILE}"),
        mesh_file=str(mesh_path),
    )
    assert builder.referenced_meshes() == {}
    placeholder, source, staged_name = builder.referenced_mesh_file()
    assert placeholder == "${GOLEM_MESH_FILE}"
    assert source == mesh_path.resolve()
    assert staged_name == "existing_mesh.exo"


def test_custom_golem_builder_accepts_external_mesh_file_name(tmp_path):
    mesh_path = tmp_path / "existing_mesh.exo"
    mesh_path.write_bytes(b"existing-exodus")
    builder = GolemCustomBuilder(
        input_file_contents=_custom_golem_input("${GOLEM_MESH_FILE}"),
        mesh_file=str(mesh_path),
        mesh_file_name="reservoir.exo",
    )
    assert builder.referenced_mesh_file()[2] == "reservoir.exo"


def test_custom_golem_builder_rejects_missing_external_mesh_file(tmp_path):
    with pytest.raises(ValueError, match="mesh_file does not exist"):
        GolemCustomBuilder(
            input_file_contents=_custom_golem_input("${GOLEM_MESH_FILE}"),
            mesh_file=str(tmp_path / "missing.exo"),
        )


# G.3: pressure/temperature IC gradients must follow actual mesh node Z range.
@pytest.mark.parametrize("mesh_type", [MeshType.IMPLICIT, MeshType.STRUCTURED])
def test_hydrothermal_gradient_uses_actual_mesh_nodes(
    mesh_type, model1_implicit_mesh, model1_structural_result, tmp_path
):
    nodes = np.asarray(model1_implicit_mesh.nodes, dtype=float).copy()
    # Make the mesh range deliberately differ from the structural grid extent.
    nodes[:, 2] = 100.0 + (nodes[:, 2] - nodes[:, 2].min()) * 0.5
    mesh = model1_implicit_mesh.model_copy(update={"mesh_type": mesh_type, "nodes": nodes})
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=mesh, geomodel_result=model1_structural_result,
        p_bottom=1.0e6, p_top=0.0, t_bottom=60.0, t_top=10.0,
    )
    assert builder.z_bottom == pytest.approx(nodes[:, 2].min())
    assert builder.z_top == pytest.approx(nodes[:, 2].max())
    assert builder.initial_temperature_gradient == pytest.approx(
        (builder.t_top - builder.t_bottom) / np.ptp(nodes[:, 2])
    )
    path = tmp_path / "gradient.i"
    builder.build_input_file(str(path))
    content = path.read_text()
    assert "[initial_pressure]" in content
    assert "[initial_temperature]" in content


def test_hydrothermal_gradient_follows_the_mesh_nodes(model1_implicit_mesh):
    """The temperature/pressure profile spans the mesh, also an unstructured one (no structural model needed)."""
    mesh = _synthetic_hydrothermal_unstructured_mesh(
        model1_implicit_mesh, with_fault=False
    )
    builder = GolemHydrothermalProblemBuilder(mesh_results=mesh)
    nodes = np.asarray(mesh.nodes, dtype=float)
    assert builder.z_bottom == pytest.approx(nodes[:, 2].min())
    assert builder.z_top == pytest.approx(nodes[:, 2].max())


# -----------------------------------------------------------------------------
# Fault damage zones: a volume with its own rock properties, the fault stays a 2D core
# -----------------------------------------------------------------------------
def test_hydrothermal_builder_gives_the_damage_zone_its_own_properties_and_keeps_the_fault_core(
    model2_zone_structural_result, model2_zone_unstructured_mesh, tmp_path
):
    zone = model2_zone_structural_result.structural_frame.get_damage_zone("fault")
    zone_props = RockUnitProperties(name=zone.name, porosity=0.0123, permeability=3.21e-17)
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model2_zone_unstructured_mesh,
        geomodel_result=model2_zone_structural_result,
        rock_properties={zone.name: zone_props},
        fault_properties=GolemFaultProperties(name="fault", aperture=0.02),
    )
    assert zone.name in dict(builder.rock_units).values()
    zone_blocks = [i for i in builder.volume_blocks if builder.block_lithology[i] == zone.id]
    assert zone_blocks, "the damage zone has no volume block"
    assert builder.fault_blocks, "the fault core (2D block) is missing"
    path = tmp_path / "zone.i"
    builder.build_input_file(str(path))
    generated = path.read_text()
    assert "3.21e-17" in generated and "0.0123" in generated  # the zone's own rock properties
    assert "material_type = FRAC" in generated  # the fault core


def test_hydrothermal_builder_matches_the_2d_block_to_its_fault(
    model2_zone_structural_result, model2_zone_unstructured_mesh
):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model2_zone_unstructured_mesh, geomodel_result=model2_zone_structural_result,
        fault_properties={"fault": GolemFaultProperties(name="fault", aperture=0.02)},
    )
    assert [builder.fault_block_faults[i] for i in builder.fault_blocks] == ["fault"]
    assert list(builder.fault_properties) == ["fault"]
    assert builder.dropped_fault_blocks == []


def test_hydrothermal_builder_zone_only_leaves_the_fault_core_out(
    model2_zone_structural_result, model2_zone_unstructured_mesh, tmp_path
):
    """Zone only: the mesh keeps its 2D block, GOLEM deletes it when reading the mesh."""
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model2_zone_unstructured_mesh, geomodel_result=model2_zone_structural_result,
        fault_properties=GolemFaultProperties(name="fault", aperture=0.02),
        zone_only_faults=["fault"],
    )
    assert builder.fault_blocks == []
    assert len(builder.dropped_fault_blocks) == 1
    assert model2_zone_unstructured_mesh.elements[builder.dropped_fault_blocks[0]].dim == 2
    path = tmp_path / "zone_only.i"
    builder.build_input_file(str(path))
    generated = path.read_text()
    assert "type = BlockDeletionGenerator" in generated
    assert f"block = '{builder.dropped_fault_blocks[0] + 1}'" in generated
    assert "material_type = FRAC" not in generated  # no fault core left


def test_hydrothermal_builder_zone_only_needs_a_damage_zone(model2_faulted_structural_result, model2_implicit_mesh):
    with pytest.raises(ValueError, match="no damage zone"):
        GolemHydrothermalProblemBuilder(
            mesh_results=model2_implicit_mesh, geomodel_result=model2_faulted_structural_result,
            zone_only_faults=["fault"],
        )


# -----------------------------------------------------------------------------
# Faults the mesh has no 2D block for: zone only, or not considered (warnings)
# -----------------------------------------------------------------------------
_BUILDER_LOGGER = "core.simulation_components.simulation_packages.golem.golem_model_builder"


def test_only_the_unstructured_mesh_has_2d_fault_blocks(model2_zone_unstructured_mesh, model2_zone_implicit_mesh):
    assert golem_builder.mesh_has_2d_fault_blocks(model2_zone_unstructured_mesh)
    assert not golem_builder.mesh_has_2d_fault_blocks(model2_zone_implicit_mesh)


def test_unstructured_mesh_names_rock_units_fault_and_boundaries(model2_zone_unstructured_mesh):
    mesh = model2_zone_unstructured_mesh
    assert {"basement", "rock1", "rock2", "rock3", "rock4", "fault_damage_zone", "fault"} <= set(mesh.block_names)
    assert mesh.block_names[-6:] == [f"boundary_{side}" for side in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")]
    assert mesh.elements[mesh.block_names.index("fault")].type == "triangle"


def test_fault_blocks_are_found_by_name_and_by_geometry_alike(model2_zone_unstructured_mesh,
                                                             model2_zone_structural_result):
    mesh = model2_zone_unstructured_mesh
    blocks = [i for i, block in enumerate(mesh.elements[:-6]) if block.type == "triangle"]
    by_name = golem_builder._match_fault_blocks(mesh, blocks, ["fault"])
    unnamed = mesh.model_copy(update={"block_names": None})  # a mesh made before block names existed
    by_geometry = golem_builder._match_fault_blocks(unnamed, blocks, ["fault"], model2_zone_structural_result)
    assert by_name == by_geometry == {i: "fault" for i in blocks}
    # neither names nor a structural model: the fault is unknown
    assert golem_builder._match_fault_blocks(unnamed, blocks, ["fault"]) == {i: None for i in blocks}


def test_a_zone_without_a_2d_block_runs_as_zone_only_with_a_warning(
    model2_zone_structural_result, model2_zone_implicit_mesh, caplog
):
    """Implicit mesh: no 2D faults, so "zone + core" (the default) can only simulate the zone."""
    with caplog.at_level("WARNING", logger=_BUILDER_LOGGER):
        builder = GolemHydrothermalProblemBuilder(
            mesh_results=model2_zone_implicit_mesh)
    assert builder.fault_blocks == []
    assert "fault are simulated as zone only" in caplog.text
    assert "NOT considered" not in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING", logger=_BUILDER_LOGGER):
        GolemHydrothermalProblemBuilder(mesh_results=model2_zone_implicit_mesh, zone_only_faults=["fault"])
    assert "zone only" not in caplog.text  # chosen explicitly: nothing to warn about


def test_a_fault_without_zone_and_2d_block_is_reported_as_not_considered(
    model2_faulted_structural_result, model2_implicit_mesh, caplog
):
    with caplog.at_level("WARNING", logger=_BUILDER_LOGGER):
        GolemHydrothermalProblemBuilder(mesh_results=model2_implicit_mesh)
    assert "fault have no damage zone" in caplog.text and "NOT considered" in caplog.text


def test_no_warning_when_every_fault_has_its_2d_block(
    model2_zone_structural_result, model2_zone_unstructured_mesh, caplog
):
    with caplog.at_level("WARNING", logger=_BUILDER_LOGGER):
        GolemHydrothermalProblemBuilder(
            mesh_results=model2_zone_unstructured_mesh,
            fault_properties=GolemFaultProperties(name="fault", aperture=0.02))
    assert "zone only" not in caplog.text and "NOT considered" not in caplog.text


# -----------------------------------------------------------------------------
# Octree-informed structured mesh (hexahedra, one block per lithology, like the
# implicit mesh)
# -----------------------------------------------------------------------------

def test_hydrothermal_builder_accepts_octree_informed_mesh(
    model1_octree_informed_mesh, model1_octree_structural_result, tmp_path
):
    mesh = model1_octree_informed_mesh
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=mesh, geomodel_result=model1_octree_structural_result, num_steps=1,
    )
    # All element blocks are material blocks (no trailing boundary blocks).
    assert builder.material_block_count == len(mesh.elements)
    assert builder.volume_blocks == list(range(len(mesh.elements)))
    # The temperature gradient is anchored to the mesh nodes.
    nodes = np.asarray(mesh.nodes, dtype=float)
    assert builder.z_bottom == pytest.approx(nodes[:, 2].min())
    assert builder.z_top == pytest.approx(nodes[:, 2].max())

    path = tmp_path / "octree.i"
    builder.build_input_file(str(path))
    validate_golem_input(path.read_text(), mesh, mesh.mesh_type)


def test_custom_golem_builder_accepts_octree_informed_mesh(model1_octree_informed_mesh):
    builder = GolemCustomBuilder(
        input_file_contents=_custom_golem_input("${GOLEM_MESH_FILE}"),
        mesh_results=model1_octree_informed_mesh,
    )
    assert builder.referenced_meshes() == {"${GOLEM_MESH_FILE}": model1_octree_informed_mesh}


def test_octree_informed_mesh_exports_to_exodus_for_golem(model1_octree_informed_mesh, tmp_path):
    """GOLEM writes its mesh with exodus_type_for(): the octree-informed mesh takes the
    implicit path, with one hexahedral element block per mesh block."""
    import meshio
    from core.meshing_components.mesh_format.exodus.Exo_format import (
        MeshType as ExodusMeshType, exodus_type_for, export_mesh_results_to_exodus,
    )
    mesh = model1_octree_informed_mesh
    assert exodus_type_for(mesh) == ExodusMeshType.IMPLICIT
    path = tmp_path / "octree.e"
    path.write_bytes(export_mesh_results_to_exodus(mesh, type=exodus_type_for(mesh)).getvalue())
    exported = meshio.read(path)
    assert [block.type for block in exported.cells] == ["hexahedron"] * len(mesh.elements)
    assert sum(len(block.data) for block in exported.cells) == sum(len(b.data) for b in mesh.elements)
