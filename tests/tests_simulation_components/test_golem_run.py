import io
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import core.simulation_components.simulation_packages.golem.golem_run as golem_run
from core.object_components import SimulationResults
from core.simulation_components.earlier_results import EarlierSimulationValues
from core.simulation_components.simulation_packages.golem.golem_model_builder import (
    GolemCustomBuilder,
    GolemHydrothermalProblemBuilder,
)


def _generated_hydro_input(model1_implicit_mesh, model1_structural_result, tmp_path):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        num_steps=1,
    )
    path = tmp_path / "generated.i"
    builder.build_input_file(str(path))
    return builder, path.read_text()


# What the faked shutil.which returns for the Docker CLI; golem_run must call this full path.
DOCKER = "/usr/bin/docker"


@pytest.fixture(autouse=True)
def _isolate_golem_execution_environment(monkeypatch):
    """Ensure Docker regression tests do not depend on the developer's shell."""
    for name in ("GOLEM_BINARY", "GOLEM_SIDECAR_BINARY", "GOLEM_WORKSPACE",
                 "GOLEM_MPI_HOST", "GOLEM_DOCKER_IMAGE"):
        monkeypatch.delenv(name, raising=False)
    # Unit tests mock subprocesses; they do not require the Docker CLI.
    real_which = golem_run.shutil.which
    monkeypatch.setattr(golem_run.shutil, "which", lambda name: "/usr/bin/" + name
                        if name in {"docker", "mpiexec"} else real_which(name))


# -----------------------------------------------------------------------------
# validate_golem_input -- pure text/mesh validation, no Docker
# -----------------------------------------------------------------------------

def test_validate_golem_input_accepts_current_builder_output(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )
    golem_run.validate_golem_input(
        content, builder.mesh_results, builder.mesh_results.mesh_type
    )


def test_validate_golem_input_rejects_missing_required_block(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )
    broken = content.replace("[Executioner]", "[NotExecutioner]", 1)

    with pytest.raises(ValueError, match="Missing required blocks: Executioner"):
        golem_run.validate_golem_input(
            broken, builder.mesh_results, builder.mesh_results.mesh_type
        )


def test_validate_golem_input_rejects_wrong_mesh_placeholder(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )
    broken = content.replace("${GOLEM_MESH_FILE}", "/tmp/hardcoded.exo", 1)

    with pytest.raises(ValueError, match="Mesh block must contain"):
        golem_run.validate_golem_input(
            broken, builder.mesh_results, builder.mesh_results.mesh_type
        )


def test_validate_golem_input_rejects_missing_material_coverage(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )

    # Remove one generated material's block assignment while leaving the
    # section itself intact. The validator must check coverage, not merely
    # count [Materials] subsections.
    broken = content.replace("    block = 1\n", "", 1)

    with pytest.raises(ValueError, match="no material assignment"):
        golem_run.validate_golem_input(
            broken, builder.mesh_results, builder.mesh_results.mesh_type
        )


def _with_block_names(content, mesh):
    """Generated input with every 'block = <id>' replaced by the block's name."""
    import re
    return re.sub(r"(?m)^(\s*block = )'?([0-9 ]+?)'?$",
                  lambda m: m.group(1) + "'" + " ".join(mesh.block_names[int(t) - 1] for t in m.group(2).split()) + "'",
                  content)


def test_validate_golem_input_accepts_block_names_of_the_mesh(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(model1_implicit_mesh, model1_structural_result, tmp_path)
    named = _with_block_names(content, builder.mesh_results)
    assert "block = 'rock1'" in named
    golem_run.validate_golem_input(named, builder.mesh_results, builder.mesh_results.mesh_type)


def test_validate_golem_input_lists_the_mesh_block_names_for_an_unknown_name(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(model1_implicit_mesh, model1_structural_result, tmp_path)
    broken = _with_block_names(content, builder.mesh_results).replace("block = 'rock1'", "block = 'rock_one'", 1)
    with pytest.raises(ValueError, match=r"'rock_one'.*basement, rock1"):
        golem_run.validate_golem_input(broken, builder.mesh_results, builder.mesh_results.mesh_type)
    unnamed = builder.mesh_results.model_copy(update={"block_names": None})
    with pytest.raises(ValueError, match="the mesh has no block names"):
        golem_run.validate_golem_input(_with_block_names(content, builder.mesh_results), unnamed, unnamed.mesh_type)


def test_validate_golem_input_rejects_variable_without_kernel(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )
    broken = content.replace(
        "[Variables]",
        "[Variables]\n  [./unused_variable]\n    order = FIRST\n    family = LAGRANGE\n  [../]",
        1,
    )

    with pytest.raises(ValueError, match="unused_variable"):
        golem_run.validate_golem_input(
            broken, builder.mesh_results, builder.mesh_results.mesh_type
        )



def test_validate_golem_input_does_not_treat_following_top_level_blocks_as_variables(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    """Regression test for custom MOOSE files where [Variables] is followed by
    top-level action/configuration blocks before [Kernels].

    Only direct children of [Variables] are variables. Top-level blocks such as
    [Problem], [GolemMapStressAction], [Kernels], [Materials], and [BCs] must
    never be reported as variables without kernels.
    """
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )

    # Insert representative top-level GOLEM/MOOSE blocks immediately after the
    # Variables parent. The corrected parser must stop at the Variables closing
    # [] and must not collect these names as variable subsections.
    variables_end = content.find("\n[]", content.find("[Variables]"))
    assert variables_end != -1
    insert_at = variables_end + len("\n[]")

    extra_top_level_blocks = """
[Problem]
  type = FEProblem
  kernel_coverage_check = false
[]

[GolemMapStressAction]
[]

"""
    content = content[:insert_at] + "\n" + extra_top_level_blocks + content[insert_at:]

    # Must not raise:
    # "The following variables do not have at least one kernel:
    #  Problem, Kernels, GolemMapStressAction, Materials, BCs"
    golem_run.validate_golem_input(
        content, builder.mesh_results, builder.mesh_results.mesh_type
    )


def test_validate_golem_input_accepts_renamed_material_blocks(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )
    n_blocks = len(model1_implicit_mesh.elements)
    names = [f"unit_{i}" for i in range(1, n_blocks + 1)]
    rename = (
        "  [rename_blocks]\n"
        "    type = RenameBlockGenerator\n"
        "    input = input_mesh\n"
        f"    old_block = '{' '.join(map(str, range(1, n_blocks + 1)))}'\n"
        f"    new_block = '{' '.join(names)}'\n"
        "  []\n"
    )
    content = content.replace("[Mesh]\n", "[Mesh]\n" + rename, 1)
    for i, name in enumerate(names, start=1):
        content = content.replace(f"block = {i}\n", f"block = '{name}'\n")
    golem_run.validate_golem_input(
        content, model1_implicit_mesh, model1_implicit_mesh.mesh_type
    )


def test_validate_golem_input_rejects_unknown_renamed_material_block(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )
    content = content.replace("block = 1\n", "block = 'hannover1'\n", 1)
    with pytest.raises(ValueError, match="Unknown material block name 'hannover1'"):
        golem_run.validate_golem_input(
            content, model1_implicit_mesh, model1_implicit_mesh.mesh_type
        )


def test_validate_golem_input_rejects_mismatched_rename_vectors(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder, content = _generated_hydro_input(
        model1_implicit_mesh, model1_structural_result, tmp_path
    )
    rename = (
        "  [rename_blocks]\n"
        "    type = RenameBlockGenerator\n"
        "    input = input_mesh\n"
        "    old_block = '1 2'\n"
        "    new_block = 'hannover1'\n"
        "  []\n"
    )
    content = content.replace("[Mesh]\n", "[Mesh]\n" + rename, 1)
    with pytest.raises(ValueError, match="same number of old_block and new_block"):
        golem_run.validate_golem_input(
            content, model1_implicit_mesh, model1_implicit_mesh.mesh_type
        )

# -----------------------------------------------------------------------------
# _stream_process -- subprocess behaviour mocked; no GOLEM executable
# -----------------------------------------------------------------------------

def test_stream_process_returns_combined_output(monkeypatch):
    class FakeStdout:
        def __init__(self):
            self._lines = iter(["first line\n", "second line\n"])

        def readline(self):
            return next(self._lines, "")

        def close(self):
            pass

    class FakeProcess:
        def __init__(self):
            self.stdout = FakeStdout()

        def wait(self):
            return 0

    monkeypatch.setattr(
        golem_run.subprocess, "Popen", lambda *args, **kwargs: FakeProcess()
    )

    output = golem_run._stream_process(["docker", "start", "-a", "fake"])
    assert output == "first line\nsecond line\n"


def test_stream_process_raises_with_transcript_on_failure(monkeypatch):
    class FakeStdout:
        def __init__(self):
            self._lines = iter(["GOLEM error\n"])

        def readline(self):
            return next(self._lines, "")

        def close(self):
            pass

    class FakeProcess:
        stdout = FakeStdout()

        def wait(self):
            return 17

    monkeypatch.setattr(
        golem_run.subprocess, "Popen", lambda *args, **kwargs: FakeProcess()
    )

    with pytest.raises(RuntimeError, match=r"(?s)status 17.*GOLEM error"):
        golem_run._stream_process(["docker", "start", "-a", "fake"])


# -----------------------------------------------------------------------------
# run_simulation_golem -- orchestration with Docker/GOLEM/Exodus fully mocked
# -----------------------------------------------------------------------------

def test_run_simulation_golem_rejects_invalid_nproc(
    model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
    )
    with pytest.raises(ValueError, match="nproc must be >= 1"):
        golem_run.run_simulation_golem(
            builder,
            image_name="unused:image",
            workspace_dir=str(tmp_path),
            nproc=0,
        )


def test_run_simulation_golem_stages_commands_and_loads_result_without_docker(
    monkeypatch, model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        num_steps=1,
    )

    # Exodus export is replaced by an in-memory fake file.
    fake_exodus = io.BytesIO(b"fake-exodus")
    monkeypatch.setattr(
        golem_run,
        "export_mesh_results_to_exodus",
        lambda mesh, type: fake_exodus,
    )

    # GOLEM itself is never launched.
    streamed = {}
    def fake_stream(command, **kwargs):
        streamed["command"] = command
        return "fake GOLEM stdout\n"
    monkeypatch.setattr(golem_run, "_stream_process", fake_stream)

    commands = []

    docker_cp_count = 0

    def fake_subprocess_run(command, text=True, capture_output=True, check=False):
        nonlocal docker_cp_count
        if len(command) >= 4 and command[:2] == [DOCKER, "cp"]:
            docker_cp_count += 1
        commands.append(command)

        # The second docker-cp copies the container working directory back.
        # Materialize a fake result there so the real runner's output discovery,
        # transcript writing, preservation, and loader call are exercised.
        if (
            len(command) >= 4
            and command[:2] == [DOCKER, "cp"]
            and docker_cp_count == 2
        ):
            destination = Path(command[3])
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "output").mkdir(exist_ok=True)
            (destination / "output" / "wbgeo.e").write_bytes(b"result")
            # Simulate MOOSE recovery/checkpoint output produced by a long
            # hydrothermal run. The runner must not expose it to output_dir.
            cp_dir = destination / "output" / "wbgeo_out_cp"
            cp_dir.mkdir(exist_ok=True)
            (cp_dir / "checkpoint_mesh.cpr").write_bytes(b"checkpoint")
            (destination / "diagnostic.csv").write_text("x,y\n1,2\n")

        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(golem_run.subprocess, "run", fake_subprocess_run)

    loaded = {}
    result = SimulationResults()
    result.nodes_by_time[0.0] = model1_implicit_mesh.nodes

    def fake_load_exodus_results(run_info):
        loaded.update(run_info)
        # The temporary Docker working-directory snapshot must be removed
        # immediately after its contents have been copied to output_dir.
        project_root = tmp_path / "project"
        assert not list(project_root.rglob("container_run"))
        return result

    monkeypatch.setattr(golem_run, "load_exodus_results", fake_load_exodus_results)

    output_dir = tmp_path / "results"
    returned = golem_run.run_simulation_golem(
        builder,
        image_name="registry.example/golem:test",
        workspace_dir=str(tmp_path / "project"),
        output_dir=str(output_dir),
        nproc=3,
    )

    assert returned is result
    # The result is self-contained: solver, console output, input, CSV tables, block names.
    assert result.solver == "golem"
    assert result.solver_output == {"golem": "fake GOLEM stdout\n"}
    assert "[Mesh]" in result.input_files["wbgeo.i"]
    assert set(result.solver_tables) == {"diagnostic.csv"}
    np.testing.assert_array_equal(result.solver_tables["diagnostic.csv"]["x"], [1.0])
    np.testing.assert_array_equal(result.solver_tables["diagnostic.csv"]["y"], [2.0])
    assert set(result.block_names.values()) == {"basement", "rock1", "rock2"}

    # docker create/cp/cp/rm were constructed, but our fake handled all of them.
    create_commands = [cmd for cmd in commands if cmd[:2] == [DOCKER, "create"]]
    assert len(create_commands) == 1
    create = create_commands[0]
    assert "registry.example/golem:test" in create
    # The host workspace is mounted at a fixed, absolute container path: the
    # host path itself may be relative or a Windows path.
    mount = create[create.index("-v") + 1]
    assert mount == f"{(tmp_path / 'project').resolve()}:/project"
    docker_shell = create[create.index("-c") + 1]
    assert "mpiexec -n 3 --allow-run-as-root" in docker_shell
    assert "/golem/golem-opt -i /tmp/wbgeo_golem_run/wbgeo.i" in docker_shell

    assert streamed["command"][0:3] == [DOCKER, "start", "-a"]
    assert any(cmd[:3] == [DOCKER, "rm", "-f"] for cmd in commands)

    # Real staging/output-preservation code still ran.
    assert (output_dir / "golem_stdout.txt").read_text() == "fake GOLEM stdout\n"
    assert (output_dir / "diagnostic.csv").exists()
    assert not (output_dir / "wbgeo_out_cp").exists()
    assert not any(
        path.is_dir() and path.name.endswith("_cp")
        for path in output_dir.rglob("*")
    )
    assert (output_dir / "wbgeo_generated.i").exists()
    assert (output_dir / "wbgeo_mesh.exo").read_bytes() == b"fake-exodus"

    generated = (output_dir / "wbgeo_generated.i").read_text()
    assert "${GOLEM_MESH_FILE}" not in generated
    assert "/tmp/wbgeo_golem_run/wbgeo_mesh.exo" in generated

    assert loaded["output_file"].endswith("wbgeo.e")
    assert loaded["stdout_file"].endswith("golem_stdout.txt")


def test_run_simulation_golem_create_failure_is_reported_without_starting_golem(
    monkeypatch, model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
    )

    fake_exodus = io.BytesIO(b"fake-exodus")
    monkeypatch.setattr(
        golem_run,
        "export_mesh_results_to_exodus",
        lambda mesh, type: fake_exodus,
    )

    monkeypatch.setattr(
        golem_run.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=125,
            stdout="",
            stderr="image not found",
        ),
    )

    def must_not_stream(command, **kwargs):
        raise AssertionError("GOLEM must not start when docker create fails")

    monkeypatch.setattr(golem_run, "_stream_process", must_not_stream)

    with pytest.raises(RuntimeError, match=r"(?s)Could not create.*image not found"):
        golem_run.run_simulation_golem(
            builder,
            image_name="missing:image",
            workspace_dir=str(tmp_path),
        )


def test_run_simulation_golem_custom_problem_keeps_checkpoint_directory(
    monkeypatch, model1_implicit_mesh, tmp_path
):
    """Custom GOLEM output keeps MOOSE *_cp checkpoint directories."""
    custom_input = """[Mesh]
  type = FileMeshGenerator
  file = ${GOLEM_MESH_FILE}
[]
[Variables]
  [pore_pressure]
  []
[]
[Kernels]
  [k]
    variable = pore_pressure
  []
[]
[Executioner]
  type = Transient
[]
[Outputs]
  [exo]
    type = Exodus
    file_base = 'output/wbgeo'
  []
[]
[BCs]
  [dummy]
    variable = pore_pressure
    boundary = top
    value = 0
  []
[]
[Materials]
  [m]
    block = '1 2 3'
  []
[]
"""

    builder = GolemCustomBuilder(
        input_file_contents=custom_input,
        mesh_results=model1_implicit_mesh,
    )

    fake_exodus = io.BytesIO(b"fake-exodus")
    monkeypatch.setattr(
        golem_run,
        "export_mesh_results_to_exodus",
        lambda mesh, type: fake_exodus,
    )

    monkeypatch.setattr(
        golem_run,
        "_stream_process",
        lambda command, **kwargs: "fake GOLEM stdout\n",
    )

    commands = []

    docker_cp_count = 0

    def fake_subprocess_run(command, text=True, capture_output=True, check=False):
        nonlocal docker_cp_count
        if len(command) >= 4 and command[:2] == [DOCKER, "cp"]:
            docker_cp_count += 1
        commands.append(command)

        if (
            len(command) >= 4
            and command[:2] == [DOCKER, "cp"]
            and docker_cp_count == 2
        ):
            destination = Path(command[3])
            destination.mkdir(parents=True, exist_ok=True)

            out_dir = destination / "output"
            out_dir.mkdir(exist_ok=True)
            (out_dir / "wbgeo.e").write_bytes(b"result")

            cp_dir = out_dir / "wbgeo_out_cp"
            cp_dir.mkdir(exist_ok=True)
            (cp_dir / "restart.cpr").write_bytes(b"checkpoint")

        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(golem_run.subprocess, "run", fake_subprocess_run)

    result = SimulationResults()
    result.nodes_by_time[0.0] = model1_implicit_mesh.nodes
    monkeypatch.setattr(
        golem_run,
        "load_exodus_results",
        lambda run_info: result,
    )

    output_dir = tmp_path / "custom_results"
    returned = golem_run.run_simulation_golem(
        builder,
        image_name="registry.example/golem:test",
        workspace_dir=str(tmp_path / "project"),
        output_dir=str(output_dir),
    )

    assert returned is result
    assert (output_dir / "wbgeo.e").exists()
    assert (output_dir / "wbgeo_out_cp").is_dir()
    assert (output_dir / "wbgeo_out_cp" / "restart.cpr").exists()

# -----------------------------------------------------------------------------
# run_simulation_golem -- custom hierarchical mesh staging
# -----------------------------------------------------------------------------

def _custom_hierarchical_input(mesh_placeholder):
    return f"""[Mesh]
  type = FileMeshGenerator
  file = {mesh_placeholder}
[]
[Variables]
  [pore_pressure]
  []
[]
[Kernels]
  [k]
    variable = pore_pressure
  []
[]
[Executioner]
  type = Transient
[]
[Outputs]
  [exo]
    type = Exodus
    file_base = 'output/wbgeo'
  []
[]
[BCs]
  [dummy]
    variable = pore_pressure
    boundary = top
    value = 0
  []
[]
[Materials]
  [m]
    block = '1 2 3'
  []
[]
"""


def _fake_docker_run(monkeypatch, model1_implicit_mesh, staged=None):
    """Replace Docker: the second `docker cp` (back from the container) writes
    a result; `staged` receives a copy of the run directory as GOLEM saw it."""
    monkeypatch.setattr(
        golem_run, "_stream_process", lambda command, **kwargs: "fake GOLEM stdout\n"
    )
    docker_cp_count = 0

    def fake_subprocess_run(command, text=True, capture_output=True, check=False):
        nonlocal docker_cp_count
        if len(command) >= 4 and command[:2] == [DOCKER, "cp"]:
            docker_cp_count += 1
            if docker_cp_count == 1 and staged is not None:
                shutil.copytree(command[2].rstrip("/."), staged, dirs_exist_ok=True)
            if docker_cp_count == 2:
                destination = Path(command[3])
                destination.mkdir(parents=True, exist_ok=True)
                if staged is not None:
                    shutil.copytree(staged, destination, dirs_exist_ok=True)
                out_dir = destination / "output"
                out_dir.mkdir(exist_ok=True)
                (out_dir / "wbgeo.e").write_bytes(b"result")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(golem_run.subprocess, "run", fake_subprocess_run)
    result = SimulationResults()
    result.nodes_by_time[0.0] = model1_implicit_mesh.nodes
    run_info_seen = {}

    def fake_load(run_info):
        run_info_seen.update(run_info)
        return result
    monkeypatch.setattr(golem_run, "load_exodus_results", fake_load)
    return result, run_info_seen


# -----------------------------------------------------------------------------
# run_simulation_golem -- auxiliary files and values of an earlier simulation
# -----------------------------------------------------------------------------

def test_run_simulation_golem_stages_auxiliary_files_unchanged(monkeypatch, model1_implicit_mesh, tmp_path):
    auxiliary_dir = tmp_path / "aux"
    auxiliary_dir.mkdir()
    (auxiliary_dir / "injection_rate.csv").write_text("time,rate\n0,1.5\n")
    builder = GolemCustomBuilder(
        input_file_contents=_custom_hierarchical_input("${GOLEM_MESH_FILE}"),
        mesh_results=model1_implicit_mesh,
        auxiliary_files_dir=str(auxiliary_dir),
    )
    monkeypatch.setattr(golem_run, "export_mesh_results_to_exodus", lambda mesh, type: io.BytesIO(b"exo"))
    staged = tmp_path / "staged"
    _fake_docker_run(monkeypatch, model1_implicit_mesh, staged)
    golem_run.run_simulation_golem(builder, image_name="registry.example/golem:test",
                                   workspace_dir=str(tmp_path / "project"), output_dir=str(tmp_path / "out"))
    assert (staged / "files" / "injection_rate.csv").read_text() == "time,rate\n0,1.5\n"


def _earlier_values(mesh, use="initial_and_boundary"):
    z = np.asarray(mesh.nodes)[:, 2]
    return EarlierSimulationValues(use=use, values={"pressure": 1e6 - 1e3 * z, "temperature": 60 - 0.05 * z},
                                   source_solver="sfepy", source_time=3.0)


def test_custom_golem_run_writes_earlier_values_as_csv_files(monkeypatch, model1_implicit_mesh, tmp_path):
    builder = GolemCustomBuilder(
        input_file_contents=_custom_hierarchical_input("${GOLEM_MESH_FILE}").replace(
            "[Executioner]", "# reads files/BC_top.csv and files/IC_temperature.csv\n[Executioner]"),
        mesh_results=model1_implicit_mesh,
        earlier_values=_earlier_values(model1_implicit_mesh),
    )
    monkeypatch.setattr(golem_run, "export_mesh_results_to_exodus", lambda mesh, type: io.BytesIO(b"exo"))
    staged = tmp_path / "staged"
    result, _ = _fake_docker_run(monkeypatch, model1_implicit_mesh, staged)
    returned = golem_run.run_simulation_golem(builder, image_name="registry.example/golem:test",
                                              workspace_dir=str(tmp_path / "project"),
                                              output_dir=str(tmp_path / "out"))
    files = staged / "files"
    names = sorted(p.name for p in files.iterdir())
    assert names == sorted(["IC_pressure.csv", "IC_temperature.csv"]
                           + [f"BC_{f}.csv" for f in ("left", "right", "front", "back", "bottom", "top")])
    top = np.loadtxt(files / "BC_top.csv", delimiter=",", comments="#")
    assert (files / "BC_top.csv").read_text().startswith("# x,y,z,pore_pressure,temperature\n")
    assert len(top) == len(model1_implicit_mesh.point_sets["top"])
    np.testing.assert_allclose(top[:, 4], 60 - 0.05 * top[:, 2])
    ic = np.loadtxt(files / "IC_pressure.csv", delimiter=",", comments="#")
    assert ic.shape == (len(model1_implicit_mesh.nodes), 4)
    assert returned.earlier_results_source["solver"] == "sfepy"
    np.testing.assert_allclose(returned.mesh_world_to_frame, np.eye(4))


def test_generated_golem_run_writes_the_values_exodus_but_never_returns_it(
        monkeypatch, model1_implicit_mesh, model1_structural_result, tmp_path):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh, geomodel_result=model1_structural_result,
        earlier_values=_earlier_values(model1_implicit_mesh), end_time=1e9)
    staged = tmp_path / "staged"
    _, run_info = _fake_docker_run(monkeypatch, model1_implicit_mesh, staged)
    golem_run.run_simulation_golem(builder, image_name="registry.example/golem:test",
                                   workspace_dir=str(tmp_path / "project"), output_dir=str(tmp_path / "out"))
    assert (staged / "earlier_values.e").is_file()
    assert not (tmp_path / "out" / "earlier_values.e").exists()
    assert run_info["output_file"].endswith("wbgeo.e")
    generated = (tmp_path / "out" / "wbgeo_generated.i").read_text()
    assert "mesh = 'earlier_values.e'" in generated


# -----------------------------------------------------------------------------
# run_simulation_golem -- external mesh-file staging
# -----------------------------------------------------------------------------

def test_run_simulation_golem_stages_external_mesh_file_without_export(
    monkeypatch, model1_implicit_mesh, tmp_path
):
    source_mesh = tmp_path / "source_mesh.exo"
    source_mesh.write_bytes(b"external-exodus")
    builder = GolemCustomBuilder(
        input_file_contents=_custom_hierarchical_input("${GOLEM_MESH_FILE}"),
        mesh_file=str(source_mesh),
        mesh_file_name="reservoir.exo",
    )

    def must_not_export(*args, **kwargs):
        raise AssertionError("external mesh_file must not be re-exported")
    monkeypatch.setattr(golem_run, "export_mesh_results_to_exodus", must_not_export)
    monkeypatch.setattr(golem_run, "_stream_process", lambda command, **kwargs: "fake GOLEM stdout\n")

    docker_cp_count = 0

    def fake_subprocess_run(command, text=True, capture_output=True, check=False):
        nonlocal docker_cp_count
        if len(command) >= 4 and command[:2] == [DOCKER, "cp"]:
            docker_cp_count += 1
        if len(command) >= 4 and command[:2] == [DOCKER, "cp"] and docker_cp_count == 2:
            destination = Path(command[3])
            destination.mkdir(parents=True, exist_ok=True)
            out_dir = destination / "output"
            out_dir.mkdir(exist_ok=True)
            (out_dir / "wbgeo.e").write_bytes(b"result")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(golem_run.subprocess, "run", fake_subprocess_run)
    result = SimulationResults()
    result.nodes_by_time[0.0] = model1_implicit_mesh.nodes
    run_info_seen = {}
    def fake_load(run_info):
        run_info_seen.update(run_info)
        return result
    monkeypatch.setattr(golem_run, "load_exodus_results", fake_load)

    output_dir = tmp_path / "external_results"
    returned = golem_run.run_simulation_golem(
        builder,
        image_name="registry.example/golem:test",
        workspace_dir=str(tmp_path / "project_external"),
        output_dir=str(output_dir),
    )

    assert returned is result
    assert (output_dir / "reservoir.exo").read_bytes() == b"external-exodus"
    generated = (output_dir / "wbgeo_generated.i").read_text()
    assert "${GOLEM_MESH_FILE}" not in generated
    assert "/tmp/wbgeo_golem_run/reservoir.exo" in generated
    assert run_info_seen["mesh_file"].endswith("reservoir.exo")
    assert "mesh1_file" not in run_info_seen and "mesh2_file" not in run_info_seen


# -----------------------------------------------------------------------------
# Three-mode runner regression tests (no actual GOLEM, Docker or SSH required)
# -----------------------------------------------------------------------------

def test_direct_golem_modes_execute_and_copy_results(
    monkeypatch, model1_implicit_mesh, model1_structural_result, tmp_path
):
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        num_steps=1,
    )
    binary = tmp_path / "golem-opt"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)


    monkeypatch.setattr(
        golem_run, "export_mesh_results_to_exodus",
        lambda mesh, type: io.BytesIO(b"fake-exodus"),
    )
    commands = []

    def fake_run(command, **kwargs):
        commands.append((command, kwargs))
        run_dir = Path(kwargs["cwd"])
        (run_dir / "output").mkdir(exist_ok=True)
        (run_dir / "output" / "wbgeo.e").write_bytes(b"result")
        (run_dir / "diagnostic.csv").write_text("value\n1\n")
        return SimpleNamespace(returncode=0, stdout="native stdout", stderr="")

    monkeypatch.setattr(golem_run.subprocess, "run", fake_run)
    result = SimulationResults()
    result.nodes_by_time[0.0] = model1_implicit_mesh.nodes
    seen = {}

    def fake_loader(run_info):
        seen.update(run_info)
        return result

    monkeypatch.setattr(golem_run, "load_exodus_results", fake_loader)
    output = tmp_path / "results"
    returned = golem_run.run_simulation_golem(
      builder, workspace_dir=str(tmp_path / "project"),
      output_dir=str(output), nproc=2,
      image_name=None,
      golem_binary=str(binary)
    )
    assert returned is result
    assert (output / "wbgeo.e").read_bytes() == b"result"
    assert (output / "diagnostic.csv").is_file()
    assert (output / "golem_stdout.txt").read_text() == "native stdout"
    assert seen["output_file"] == str(output / "wbgeo.e")
    command = commands[0][0]
    assert command[:4] == ["mpiexec", "-n", "2", "--allow-run-as-root"]
    assert str(binary) in command
    assert not any(item[0][0] in ("docker", DOCKER) for item in commands)


def test_direct_modes_failure_reports_diagnostics_and_skips_result_loading(
    monkeypatch, model1_implicit_mesh, model1_structural_result, tmp_path
):
    """Exercise the real local/sidecar runner failure branch without GOLEM or MPI."""
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        num_steps=1,
    )
    binary = tmp_path / "golem-opt"
    binary.write_text("#!/bin/sh\\nexit 0\\n")
    binary.chmod(0o755)

    monkeypatch.setattr(
        golem_run, "export_mesh_results_to_exodus",
        lambda mesh, type: io.BytesIO(b"fake-exodus"),
    )
    calls = []

    def failed_run(command, **kwargs):
        calls.append((command, kwargs))
        # A failed solver may leave partial files in its working directory.
        run_dir = Path(kwargs["cwd"])
        (run_dir / "output").mkdir(exist_ok=True)
        (run_dir / "output" / "partial.e").write_bytes(b"incomplete")
        return SimpleNamespace(
            returncode=17,
            stdout="nonlinear solve failed",
            stderr="convergence error",
        )

    monkeypatch.setattr(golem_run.subprocess, "run", failed_run)

    def must_not_load(_):
        raise AssertionError("Result loader must not run after GOLEM failure")

    monkeypatch.setattr(golem_run, "load_exodus_results", must_not_load)
    output_dir = tmp_path / "results"

    with pytest.raises(RuntimeError) as error:
        golem_run.run_simulation_golem(
            builder,
            workspace_dir=str(tmp_path / "project"),
            output_dir=str(output_dir),
            nproc=2,
            golem_binary=str(binary)
        )

    message = str(error.value)
    assert "exit code 17" in message
    assert "Working directory:" in message
    assert "nonlinear solve failed" in message
    assert "convergence error" in message
    assert str(binary) in message
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[:4] == ["mpiexec", "-n", "2", "--allow-run-as-root"]
    assert str(binary) in command
    assert not (output_dir / "partial.e").exists(), (
        "A failed run must not copy partial solver output into the results directory"
    )

# G.2: checkpoint cleanup must execute after, not inside, the copy loop.
def test_checkpoint_cleanup_is_outside_copy_loop():
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(golem_run.run_simulation_golem)))
    loops = [node for node in ast.walk(tree) if isinstance(node, (ast.For, ast.AsyncFor))]
    copy_loops = [node for node in loops if isinstance(node.target, ast.Name)
                  and node.target.id == "item"]
    assert copy_loops, "Expected the GOLEM output item-copy loop"
    for loop in copy_loops:
        assert not any(isinstance(node, ast.Call)
                       and isinstance(node.func, ast.Attribute)
                       and node.func.attr == "rglob"
                       for statement in loop.body for node in ast.walk(statement)), (
            "Checkpoint recursive scanning must not be repeated for every copied item"
        )

def test_direct_modes_remove_generated_checkpoints_but_keep_other_outputs(
    monkeypatch, model1_implicit_mesh, model1_structural_result, tmp_path
):
    """G.2: local/sidecar must match Docker's generated-problem cleanup."""
    builder = GolemHydrothermalProblemBuilder(
        mesh_results=model1_implicit_mesh,
        geomodel_result=model1_structural_result,
        num_steps=1,
    )
    binary = tmp_path / "golem-opt"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)

    monkeypatch.setattr(
        golem_run, "export_mesh_results_to_exodus",
        lambda mesh, type: io.BytesIO(b"fake-exodus"),
    )

    def fake_run(command, **kwargs):
        run_dir = Path(kwargs["cwd"])
        generated = run_dir / "output"
        generated.mkdir(exist_ok=True)
        (generated / "wbgeo.e").write_bytes(b"result")
        checkpoint = generated / "wbgeo_out_cp"
        checkpoint.mkdir()
        (checkpoint / "restart.cpr").write_bytes(b"checkpoint")
        (generated / "diagnostic.csv").write_text("x\n1\n")
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    monkeypatch.setattr(golem_run.subprocess, "run", fake_run)
    result = SimulationResults()
    result.nodes_by_time[0.0] = model1_implicit_mesh.nodes
    monkeypatch.setattr(golem_run, "load_exodus_results", lambda _: result)
    output = tmp_path / "results"
    assert golem_run.run_simulation_golem(
        builder, workspace_dir=str(tmp_path / "project"), output_dir=str(output),
      image_name=None,
      golem_binary=str(binary)
    ) is result
    assert (output / "wbgeo.e").exists()
    assert (output / "diagnostic.csv").exists()
    assert not (output / "wbgeo_out_cp").exists()


# -----------------------------------------------------------------------------
# Streaming output: exercise the imported production helper with real subprocesses
# -----------------------------------------------------------------------------

def test_stream_silent_by_default(capsys):
    output = golem_run._stream_process(
        [sys.executable, "-c", "print('hello')"],
        heartbeat_seconds=0.1, stream_output=False,
    )
    assert "hello" in output
    assert capsys.readouterr().out == ""


def test_stream_opt_in(capsys):
    output = golem_run._stream_process(
        [sys.executable, "-c", "print('hello')"],
        heartbeat_seconds=0.1, stream_output=True,
    )
    assert "hello" in output
    assert "hello" in capsys.readouterr().out


def test_stream_failure_reports_output():
    with pytest.raises(RuntimeError, match="GOLEM exited with status 7") as error:
        golem_run._stream_process(
            [sys.executable, "-c", "print('failure'); raise SystemExit(7)"],
            stream_output=False,
        )
    assert "failure" in str(error.value)


def test_runner_stream_output_defaults_to_false():
    import inspect
    assert inspect.signature(golem_run.run_simulation_golem).parameters[
        "stream_output"
    ].default is False


def test_stream_failure_includes_output_and_exit_status():
    with pytest.raises(RuntimeError) as error:
        golem_run._stream_process(
            [sys.executable, "-c", "import sys; print('solver failed'); sys.exit(17)"],
            stream_output=False,
        )
    assert "status 17" in str(error.value)
    assert "solver failed" in str(error.value)
