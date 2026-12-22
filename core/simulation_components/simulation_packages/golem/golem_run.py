"""Run a generated GOLEM problem in Docker and return its output paths."""
from __future__ import annotations

import logging
import os
import queue
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import typing
import uuid

import numpy as np
from pathlib import Path
from typing import Dict, Optional, Union

from core.meshing_components.mesh_format.exodus.Exo_format import (
    export_mesh_results_to_exodus,
    exodus_type_for,
)
from core.meshing_components.block_names import block_name_ids
from core.object_components import MeshResults, MeshType, SimulationResults
from core.simulation_components.output_format.csv_tables import read_numeric_csv
from core.simulation_components.output_format.exodus.unified_format_exodus import (
    load_exodus_results,
)

from core.simulation_components.simulation_packages.golem.golem_model_builder import (
    GolemCustomBuilder,
    GolemHydrothermalProblemBuilder,
    GolemSimpleReservoirBuilder,
)
from core.simulation_components.earlier_results import GOLEM_VALUES_EXODUS

from core.simulation_components.simulation_packages.golem.golem_input_parser import (
    locate_blocks, direct_children, block_body,
)

logger = logging.getLogger(__name__)


def validate_golem_input(content: str, mesh_results, mesh_type: MeshType) -> None:
    """Validate a GOLEM/MOOSE input before starting Docker.

    This mirrors the structural checks used by ``simulation_run`` while
    accepting both modern ``[name]`` and legacy ``[./name]`` MOOSE subsection
    syntax, which is emitted by the GOLEM builders in this module family.
    """
    required_blocks = [
        "Mesh",
        "Variables",
        "Kernels",
        "Executioner",
        "Outputs",
        "BCs",
        "Materials",
    ]
    _, parsed_blocks = locate_blocks(content)
    present_top_level = {block.name for block in parsed_blocks if block.depth == 0}
    missing = [block for block in required_blocks if block not in present_top_level]
    if missing:
        raise ValueError("Missing required blocks: " + ", ".join(missing))

    mesh_pattern = re.compile(
        r"""
        ^\s*\[Mesh\]\s*$
        .*?
        ^\s*type\s*=\s*FileMeshGenerator\s*$
        .*?
        ^\s*file\s*=\s*\$\{GOLEM_MESH_FILE\}\s*$
        """,
        re.DOTALL | re.MULTILINE | re.VERBOSE,
    )
    if not mesh_pattern.search(content):
        raise ValueError(
            "Mesh block must contain type = FileMeshGenerator and "
            "file = ${GOLEM_MESH_FILE}"
        )

    # Shared block locator handles nested modern/legacy syntax, comments and
    # quoted values consistently.
    extract_parent_block = block_body
    get_direct_child_blocks = direct_children

    materials_content = extract_parent_block(content, "Materials")
    if not materials_content.strip():
        raise ValueError("Materials block is empty")

    material_sections = get_direct_child_blocks(content, "Materials")
    if not material_sections:
        raise ValueError("No material definitions found inside the [Materials] block")

    if mesh_type == MeshType.UNSTRUCTURED:
        n_mesh_blocks = len(mesh_results.elements) - 6
    else:
        n_mesh_blocks = len(mesh_results.elements)

    if n_mesh_blocks <= 0:
        raise ValueError("The mesh has no exportable material blocks")

    # A material section does not have to correspond one-to-one with a mesh
    # block.  GolemSimpleReservoirBuilder intentionally groups several
    # mesh blocks into sections such as [uniform_rock], [fractures], and [well].
    # Validate the actual block assignments instead of counting subsections.
    # Material assignments may use either numeric Exodus block IDs or names
    # introduced by a MOOSE RenameBlockGenerator.  Resolve renamed blocks back
    # to their original numeric Exodus IDs so the coverage check below remains
    # valid for both forms.
    # Block names of the mesh itself (MeshResults.block_names, written to the
    # Exodus file), e.g. block = 'rock1'.
    mesh_name_to_id = block_name_ids(getattr(mesh_results, "block_names", None), n_mesh_blocks)
    rename_name_to_id = {}
    rename_sections = re.finditer(
        r"type\s*=\s*RenameBlockGenerator(?P<body>.*?)(?=^\s*\[\]\s*$)",
        content,
        re.MULTILINE | re.DOTALL,
    )
    for section in rename_sections:
        body = section.group("body")
        old_match = re.search(
            r"old_block\s*=\s*(['\"])(.*?)\1", body, re.DOTALL
        )
        new_match = re.search(
            r"new_block\s*=\s*(['\"])(.*?)\1", body, re.DOTALL
        )
        if not old_match or not new_match:
            continue
        old_tokens = old_match.group(2).split()
        new_tokens = new_match.group(2).split()
        if len(old_tokens) != len(new_tokens):
            raise ValueError(
                "RenameBlockGenerator must contain the same number of "
                f"old_block and new_block entries ({len(old_tokens)} != "
                f"{len(new_tokens)})"
            )
        for old_token, new_name in zip(old_tokens, new_tokens):
            try:
                old_id = int(old_token)
            except ValueError as exc:
                if old_token not in mesh_name_to_id:
                    raise ValueError(
                        f"Invalid old_block {old_token!r} in RenameBlockGenerator: neither a block "
                        f"number nor a block name of the mesh"
                    ) from exc
                old_id = mesh_name_to_id[old_token]
            if new_name in rename_name_to_id and rename_name_to_id[new_name] != old_id:
                raise ValueError(
                    f"RenameBlockGenerator assigns duplicate new block name "
                    f"{new_name!r} to multiple block IDs"
                )
            rename_name_to_id[new_name] = old_id

    material_block_ids = set()
    for match in re.finditer(
        r"^\s*block\s*=\s*['\"]?([^'\"#\n]+)['\"]?\s*(?:#.*)?$",
        materials_content,
        re.MULTILINE,
    ):
        for token in match.group(1).split():
            try:
                material_block_ids.add(int(token))
            except ValueError:
                if token in rename_name_to_id:
                    material_block_ids.add(rename_name_to_id[token])
                elif token in mesh_name_to_id:
                    material_block_ids.add(mesh_name_to_id[token])
                else:
                    known = ", ".join(mesh_name_to_id) or "none (the mesh has no block names)"
                    raise ValueError(
                        f"Unknown material block name {token!r} in [Materials]: it is neither "
                        f"a block number, a block name of the mesh ({known}) nor a name "
                        f"defined by RenameBlockGenerator"
                    )

    if not material_block_ids:
        raise ValueError(
            "No material 'block = ...' assignments found inside [Materials]"
        )

    # Blocks a BlockDeletionGenerator removes (e.g. the 2D cores of faults simulated
    # by their damage zone only) need no material.
    deleted_block_ids = set()
    for section in re.finditer(
        r"type\s*=\s*BlockDeletionGenerator(?P<body>.*?)(?=^\s*\[\]\s*$)",
        content,
        re.MULTILINE | re.DOTALL,
    ):
        block_match = re.search(r"^\s*block\s*=\s*['\"]?([^'\"#\n]+)", section.group("body"), re.MULTILINE)
        if block_match:
            for token in block_match.group(1).split():
                if token.isdigit():
                    deleted_block_ids.add(int(token))
                elif token in mesh_name_to_id:
                    deleted_block_ids.add(mesh_name_to_id[token])

    expected_block_ids = set(range(1, n_mesh_blocks + 1)) - deleted_block_ids
    missing_material_ids = sorted(expected_block_ids - material_block_ids)
    extra_material_ids = sorted(material_block_ids - expected_block_ids)

    if missing_material_ids:
        raise ValueError(
            "The following mesh blocks have no material assignment: "
            + ", ".join(map(str, missing_material_ids))
        )
    if extra_material_ids:
        raise ValueError(
            "The [Materials] block references non-exportable mesh block ids: "
            + ", ".join(map(str, extra_material_ids))
        )

    variable_names = get_direct_child_blocks(content, "Variables")
    if not variable_names:
        raise ValueError("No variables found inside the [Variables] block")

    kernels_content = extract_parent_block(content, "Kernels")
    if not kernels_content.strip():
        raise ValueError("Kernels block is empty")

    kernel_variables = set(
        re.findall(
            r"^\s*variable\s*=\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*$",
            kernels_content,
            re.MULTILINE,
        )
    )
    variables_without_kernel = [
        variable for variable in variable_names if variable not in kernel_variables
    ]
    if variables_without_kernel:
        raise ValueError(
            "The following variables do not have at least one kernel: "
            + ", ".join(variables_without_kernel)
        )

    logger.info(
        "GOLEM input validation successful: %d mesh blocks covered by %d material sections; variables=%s",
        n_mesh_blocks,
        len(material_sections),
        ", ".join(variable_names),
    )


def _stream_process(command, heartbeat_seconds: float = 10.0, *, stream_output: bool = True, cwd=None) -> str:
    """Capture GOLEM output; optionally display live lines and heartbeats."""
    def emit(*args, **kwargs):
        if stream_output:
            print(*args, **kwargs)
    logger.info("Starting GOLEM: %s", shlex.join(command))
    emit("\n" + "=" * 72, flush=True)
    emit("Starting GOLEM simulation", flush=True)
    emit("Command:", shlex.join(command), flush=True)
    emit("=" * 72, flush=True)

    process = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, universal_newlines=True,
    )
    if process.stdout is None:
        raise RuntimeError("Could not capture GOLEM output")

    output_queue = queue.Queue()

    def read_output() -> None:
        try:
            for output_line in iter(process.stdout.readline, ""):
                output_queue.put(output_line)
        finally:
            process.stdout.close()
            output_queue.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()

    lines = []
    start_time = time.monotonic()
    last_activity = start_time
    while True:
        try:
            line = output_queue.get(timeout=heartbeat_seconds)
        except queue.Empty:
            elapsed = time.monotonic() - start_time
            silent = time.monotonic() - last_activity
            emit(
                f"[GOLEM still running: elapsed {elapsed:.0f} s; "
                f"no new output for {silent:.0f} s]",
                flush=True,
            )
            continue

        if line is None:
            break
        emit(line, end="", flush=True)
        logger.debug("GOLEM: %s", line.rstrip())
        lines.append(line)
        last_activity = time.monotonic()

    reader.join()
    return_code = process.wait()
    output = "".join(lines)
    if return_code:
        raise RuntimeError(f"GOLEM exited with status {return_code}:\n{output}")
    elapsed = time.monotonic() - start_time
    logger.info("GOLEM finished in %.1f s.", elapsed)
    emit("=" * 72, flush=True)
    emit(f"GOLEM completed successfully in {elapsed:.1f} seconds", flush=True)
    emit("=" * 72 + "\n", flush=True)
    return output



def _read_solver_tables(output: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """GOLEM's CSV output files as numeric tables, keyed by path relative to `output`."""
    tables = {}
    for path in sorted(output.rglob("*.csv")):
        if any(part.endswith("_cp") for part in path.relative_to(output).parts):
            continue
        table = read_numeric_csv(path)
        if table is not None:
            tables[path.relative_to(output).as_posix()] = table
    return tables


def _builder_block_names(problem) -> Dict[int, str]:
    """Block names a generated GOLEM problem knows (Exodus ids are 1-based).

    Names written into the Exodus file itself take precedence over these.
    """
    names: Dict[int, str] = {}
    if isinstance(problem, GolemHydrothermalProblemBuilder):
        for index in problem.volume_blocks:
            names[index + 1] = problem._rock_name(problem.block_lithology[index])
        for ordinal, index in enumerate(problem.fault_blocks):
            names[index + 1] = list(problem.fault_properties)[ordinal]
    elif isinstance(problem, GolemSimpleReservoirBuilder):
        groups = (
            (problem.volume_blocks, "reservoir_rock"),
            (problem.geological_fault_blocks, "geological_fault"),
            (problem.fracture_blocks, "fracture"),
            (problem.well_blocks, "well"),
        )
        for block_ids, label in groups:
            for k, block_id in enumerate(block_ids, start=1):
                names[block_id] = label if len(block_ids) == 1 else f"{label}_{k}"
    return names


def load_golem_results(result_file: Union[str, os.PathLike],
                       mesh_results: Optional[MeshResults] = None) -> SimulationResults:
    """Load the Exodus output of a GOLEM (or other MOOSE) run made outside
    WBGeo, e.g. on a cluster, as SimulationResults.

    The results can then be used like those of Run GOLEM Simulation, in
    particular as earlier results of a finer model.

    :param result_file: The Exodus output file (.e). CSV files in its
        directory are read as solver tables.
    :param mesh_results: The WBGeo mesh the run used (exported from WBGeo).
        Gives the mesh's frame, so a finer model inside it is placed
        correctly, and block names the file does not carry. Leave it out only
        if the mesh has no rotation or shift (no hierarchy frame).
    """
    path = Path(result_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"GOLEM result file not found: {path}")
    results = load_exodus_results(str(path))
    if not results.nodes_by_time:
        raise ValueError(f"The Exodus file at {path} contained no readable time steps.")
    results.solver = "golem"
    results.solver_tables = _read_solver_tables(path.parent)
    if mesh_results is not None:
        frame = getattr(mesh_results, "hierarchy_world_to_frame", None)
        results.mesh_world_to_frame = None if frame is None else np.asarray(frame, dtype=float)
        # Exodus block ids are 1-based positions; names in the file take precedence.
        names = {i + 1: name for i, name in enumerate(mesh_results.block_names or [])}
        results.block_names = {**names, **results.block_names}
        n_mesh, n_file = len(mesh_results.nodes), len(results.nodes_by_time[sorted(results.nodes_by_time)[-1]])
        if n_mesh != n_file:
            logger.warning("The GOLEM result has %d nodes, the given mesh %d: check that the run used this mesh.",
                           n_file, n_mesh)
    return results


#: Where run_simulation_golem mounts the host workspace_dir inside the GOLEM container.
CONTAINER_WORKSPACE = "/project"


def run_simulation_golem(
    problem: Union[
        GolemHydrothermalProblemBuilder,
        GolemSimpleReservoirBuilder,
        GolemCustomBuilder,
    ],
    image_name: Optional[str] = None,
    golem_binary: str = "/golem/golem-opt",
    output_dir: Optional[str] = None,
    nproc: int = 4,
    temporary: bool = True,
    workspace_dir: str = "/project",
    stream_output: bool = False,
) -> SimulationResults:
    """
    Build or copy, validate and execute a GOLEM input against a WBGeo mesh.
    
    If image_name is provided:
    Input and mesh files are copied into a  directory in a named container, results are copied back after the
    run, and the container (including its temporary directory) is removed.
    
    :param problem: may be an automatically generated hydrothermal/simple-reservoir problem or a ``GolemCustomBuilder`` containing complete caller-supplied GOLEM input.
    :param image_name: (optional) whether to spawn a docker container with golem
    :param golem_binary: where golem is installed on the host (or in the docker container)
    :param output_dir: (optional) where to write the output to
    :param nproc: nproc
    :param temporary: whether to delete the working directory afterwards
    :param workspace_dir: the directory in which golem should be executed (on the host or in the container)
    :param stream_output: whether golem process should be streamed
    :return: the simulation results
    """

    if nproc < 1:
        raise ValueError("nproc must be >= 1")

    create_docker = image_name is not None
    # Call the Docker CLI by its full path. On Windows, gmsh.initialize()
    # overwrites the process PATH with a stale copy (os.environ keeps the
    # right one), so a bare "docker" fails with WinError 2 in any script
    # that meshed with gmsh before running GOLEM.
    docker = shutil.which("docker") if create_docker else None
    if create_docker and docker is None:
        raise RuntimeError("Docker CLI not found, but image_name was given. Install Docker or omit "
                           "image_name to run GOLEM on the host.")
    if not create_docker and shutil.which("mpiexec") is None:
        raise RuntimeError("mpiexec not found on PATH; it is required to run GOLEM on the host. "
                           "Pass image_name to run GOLEM in Docker instead.")

    project = Path(workspace_dir).resolve()
    project.mkdir(parents=True, exist_ok=True)
    output = Path(output_dir).resolve() if output_dir else project / "golem_output"
    output.mkdir(parents=True, exist_ok=True)



    if temporary:
        run_dir = Path(tempfile.mkdtemp(prefix="golem_run_", dir=project))
    else:
        # the directory we work in, shared as a docker volume/copied into the docker
        run_dir = Path(workspace_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

    container_name = f"wbgeo_golem_{uuid.uuid4().hex[:12]}"
    container_created = False
    try:
        input_path = run_dir / "wbgeo.i"
        problem.build_input_file(str(input_path))
        earlier_values = getattr(problem, "earlier_values", None)

        # Stage only explicitly supplied auxiliary GOLEM input files.
        # The directory is copied as `files/` so relative references such as
        # `files/injection_flowrate.csv` resolve from the Docker run directory.
        if isinstance(problem, GolemCustomBuilder) and problem.auxiliary_files_dir:
            source_aux_dir = Path(problem.auxiliary_files_dir).expanduser().resolve()
            if not source_aux_dir.is_dir():
                raise ValueError(
                    "GOLEM auxiliary_files_dir does not exist or is not a directory: "
                    f"{source_aux_dir}"
                )
            target_aux_dir = run_dir / "files"
            shutil.copytree(source_aux_dir, target_aux_dir, dirs_exist_ok=True)
            logger.info("Staged GOLEM auxiliary files: %s -> %s", source_aux_dir, target_aux_dir)
        else:
            target_aux_dir = None

        # Values of an earlier simulation (after the auxiliary files, which
        # they replace on a name clash).
        auxiliary_files = []
        if hasattr(problem, "write_auxiliary_files"):
            auxiliary_files = problem.write_auxiliary_files(str(run_dir))
            if auxiliary_files:
                logger.info("Wrote the earlier simulation's values: %s", ", ".join(auxiliary_files))

        container_run = "/tmp/wbgeo_golem_run"
        generated = input_path.read_text(encoding="utf-8")

        external_mesh_mode = False
        if isinstance(problem, GolemCustomBuilder):
            referenced_meshes = problem.referenced_meshes()
            external_mesh = problem.referenced_mesh_file()
        else:
            referenced_meshes = {"${GOLEM_MESH_FILE}": problem.mesh_results}
            external_mesh = None

        # Paths embedded in wbgeo.i must belong to the namespace where GOLEM
        # actually executes.  Host paths (for example /Users/... on macOS) are
        # not visible inside Docker; the complete staging directory is copied
        # to container_run before the container starts.
        if create_docker:
            execution_run_dir = container_run
        else:
            execution_run_dir = str(run_dir)

        mesh_specs = {
            "${GOLEM_MESH_FILE}": (
                "wbgeo_mesh.exo",
                f"{execution_run_dir}/wbgeo_mesh.exo",
            ),
        }
        mesh_paths = {}

        # WBGeo MeshResults modes: export to Exodus exactly as before.
        for placeholder, mesh in referenced_meshes.items():
            filename, container_mesh = mesh_specs[placeholder]
            mesh_path_item = run_dir / filename
            exo = export_mesh_results_to_exodus(mesh, type=exodus_type_for(mesh))
            mesh_path_item.write_bytes(exo.getbuffer())
            mesh_paths[placeholder] = mesh_path_item
            generated = generated.replace(placeholder, container_mesh)

        # External mesh-file mode: copy the existing file; do not re-export it.
        if external_mesh is not None:
            external_mesh_mode = True
            placeholder, source_mesh, requested_name = external_mesh
            staged_name = Path(requested_name).name
            staged_mesh = run_dir / staged_name
            shutil.copy2(source_mesh, staged_mesh)
            container_mesh = f"{execution_run_dir}/{staged_name}"
            mesh_paths[placeholder] = staged_mesh
            generated = generated.replace(placeholder, container_mesh)

        # WBGeo meshes retain the detailed material/block validation. An external
        # mesh has no MeshResults metadata, so validate the input structure and
        # let GOLEM/MOOSE validate block/material compatibility against the file.
        if referenced_meshes:
            validation_mesh = next(iter(referenced_meshes.values()))
            validate_golem_input(
                input_path.read_text(encoding="utf-8"),
                validation_mesh,
                validation_mesh.mesh_type,
            )
        elif external_mesh_mode:
            required_blocks = ["Mesh", "Variables", "Kernels", "Executioner", "Outputs", "BCs", "Materials"]
            missing = [
                block for block in required_blocks
                if not re.search(rf"^\s*\[{re.escape(block)}\]\s*$", generated, re.MULTILINE)
            ]
            if missing:
                raise ValueError("Missing required blocks: " + ", ".join(missing))

        input_path.write_text(generated, encoding="utf-8", newline="\n")

        mesh_path = mesh_paths.get("${GOLEM_MESH_FILE}")

        logger.debug("GOLEM host staging directory: %s", run_dir)
        logger.debug("Input to copy: %s", input_path)
        logger.debug("Mesh to copy: %s", mesh_path)
        if create_docker:
            logger.debug("Docker container: %s", container_name)
        logger.debug("MPI processes: %d", nproc)

        # Resolve executable and input paths in the namespace where GOLEM runs.
        # Host paths (for example /Users/... on macOS) are not valid inside
        # Docker, because the staged run directory is copied to container_run.
        if create_docker:
            golem_input_path = f"{container_run}/wbgeo.i"
        else:
            golem_input_path = str(input_path)

        golem_command = ["mpiexec", "-n", str(nproc), "--allow-run-as-root"]
        golem_command.extend([str(golem_binary), "-i", golem_input_path])

        if create_docker:  # run via docker create/run
            docker_command = (
                #f'export LD_LIBRARY_PATH="{golem_library_path}:$LD_LIBRARY_PATH"; ' # todo: check if still required?
                f'set -e; mkdir -p "{container_run}/output"; '
                f'cd "{container_run}"; '
                f'{shlex.join(golem_command)}'
            )
            create_command = [
                docker, "create", "--name", container_name, "-i",
                # workspace_dir is a host path (it may be relative or a Windows
                # path, which Docker rejects as a mount target). GOLEM runs in
                # container_run, filled by docker cp below, so the workspace
                # is mounted at a fixed container path.
                "-v", f"{project}:{CONTAINER_WORKSPACE}",
                image_name,
                "-c", docker_command,
            ]
            created = subprocess.run(
                create_command, text=True, capture_output=True, check=False
            )
            if created.returncode:
                raise RuntimeError(
                    "Could not create the GOLEM Docker container:\n"
                    + created.stdout + created.stderr
                )
            container_created = True

            # Copy the complete staging directory so the input and mesh exist in
            # the container independently of the host bind mount.
            copied = subprocess.run(
                [docker, "cp", str(run_dir) + "/.",
                 f"{container_name}:{container_run}"],
                text=True, capture_output=True, check=False,
            )
            if copied.returncode:
                raise RuntimeError(
                    "Could not copy GOLEM input files into the container:\n"
                    + copied.stdout + copied.stderr
                )

            transcript = _stream_process([docker, "start", "-a", container_name], stream_output=stream_output)

            # Copy the ENTIRE GOLEM working directory back from the container.
            # Some MOOSE outputs (especially CSV when no file_base is given) are
            # written directly beside wbgeo.i rather than inside output/.
            container_snapshot = run_dir / "container_run"
            container_snapshot.mkdir(exist_ok=True)

            copied_back = subprocess.run(
                [docker, "cp", f"{container_name}:{container_run}/.",
                 str(container_snapshot)],
                text=True, capture_output=True, check=False,
            )
            if copied_back.returncode:
                raise RuntimeError(
                    "GOLEM completed but its working directory could not be copied "
                    "from Docker:\n" + copied_back.stdout + copied_back.stderr
                )

            # First preserve everything explicitly written under output/ at the
            # root of the caller's output_dir.
            staged_output = container_snapshot / "output"
            if staged_output.is_dir():
                shutil.copytree(staged_output, output, dirs_exist_ok=True)

            # Then preserve generated files/directories written directly in the
            # GOLEM working directory. Do not re-copy the staged input/mesh or the
            # output directory itself; those inputs are saved below with stable
            # WBGeo names.
            # The values file is an input; it must not be mistaken for the result.
            excluded_root_names = {"wbgeo.i", "wbgeo_mesh.exo", GOLEM_VALUES_EXODUS, "output"}
            excluded_root_names.update(path.name for path in mesh_paths.values())
            for item in container_snapshot.iterdir():
                if item.name in excluded_root_names:
                    continue
                destination = output / item.name
                if item.is_dir():
                    shutil.copytree(item, destination, dirs_exist_ok=True)
                elif item.is_file():
                    shutil.copy2(item, destination)

            # The Docker working directory has now been fully copied into the
            # caller's output directory (with checkpoint directories preserved
            # for custom inputs). Remove the temporary host-side snapshot immediately
            # instead of keeping a duplicate until the end of the run.
            shutil.rmtree(container_snapshot, ignore_errors=True)

            copied_files = sorted(
                (path for path in output.rglob("*") if path.is_file()),
                key=lambda path: str(path),
            )
            logger.info("Copied %d GOLEM output file(s) to %s", len(copied_files), output)
            for path in copied_files:
                logger.debug("  %s", path.relative_to(output))
        else:
            # if golem is installed locally: Run the golem command directly
            if stream_output:
                transcript = _stream_process(golem_command, cwd=run_dir, stream_output=True)
            else:
                res = subprocess.run(golem_command, cwd=run_dir, capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(
                        f"GOLEM execution failed (exit code {res.returncode}).\n"
                        f"Command: {shlex.join(golem_command)}\n"
                        f"Working directory: {run_dir}\n"
                        f"stdout:\n{res.stdout or '(empty)'}\n"
                        f"stderr:\n{res.stderr or '(empty)'}"
                    )
                transcript = res.stdout
            # Direct and shared-workspace executions write to run_dir. Copy
            # outputs to output_dir so result loading works in every mode.
            if (run_dir / "output").is_dir() and (run_dir / "output").resolve() != output:
                shutil.copytree(run_dir / "output", output, dirs_exist_ok=True)
            excluded = {"wbgeo.i", "wbgeo_mesh.exo", GOLEM_VALUES_EXODUS, "output"}
            excluded.update(path.name for path in mesh_paths.values())
            for item in run_dir.iterdir():
                if item.name in excluded or item.resolve() == output:
                    continue
                target = output / item.name
                if item.is_dir():
                    shutil.copytree(item, target, dirs_exist_ok=True)
                elif item.is_file():
                    shutil.copy2(item, target)
            copied_files = sorted(path for path in output.rglob("*") if path.is_file())

        # Automatically generated WBGeo problems do not need GOLEM/MOOSE
        # recovery directories in their returned results. Custom GOLEM
        # inputs may intentionally request checkpoints for restart, so
        # preserve those directories for GolemCustomBuilder runs.
        if not isinstance(problem, GolemCustomBuilder):
            checkpoint_dirs = sorted(
                (
                    path
                    for path in output.rglob("*")
                    if path.is_dir() and path.name.endswith("_cp")
                ),
                key=lambda path: len(path.parts),
                reverse=True,
            )
            for checkpoint_dir in checkpoint_dirs:
                shutil.rmtree(checkpoint_dir, ignore_errors=True)


        # Exodus is still required to load the numerical result into WBGeo,
        # but the search below does not restrict which files are preserved.
        candidates = list(output.rglob("*.e")) + list(output.rglob("*.exo"))
        if not candidates:
            copied_listing = "\n".join(
                f"  {path.relative_to(output)}" for path in copied_files
            ) or "  <none>"
            raise RuntimeError(
                "GOLEM completed and its output files were copied, but no "
                f"Exodus result exists in {output}. Copied files:\n"
                + copied_listing
            )
        result_file = max(candidates, key=lambda path: path.stat().st_mtime)

        transcript_path = output / "golem_stdout.txt"
        transcript_path.write_text(transcript, encoding="utf-8")
        if temporary:
            # Preserve the generated inputs beside results before cleanup.
            saved_input = output / "wbgeo_generated.i"
            shutil.copy2(input_path, saved_input)
            saved_mesh_paths = {}
            for placeholder, source_path in mesh_paths.items():
                destination = output / source_path.name
                shutil.copy2(source_path, destination)
                saved_mesh_paths[placeholder] = destination
            saved_mesh = saved_mesh_paths.get("${GOLEM_MESH_FILE}")
        else:
            saved_input = input_path
            saved_mesh_paths = dict(mesh_paths)
            saved_mesh = mesh_path

        run_info = {
            "input_file": str(saved_input),
            "mesh_file": str(saved_mesh),
            "output_file": str(result_file),
            "output_dir": str(output),
            "stdout_file": str(transcript_path),
        }
        logger.debug("GOLEM Exodus result: %s", result_file)
        logger.debug("Loading GOLEM Exodus result into SimulationResults...")
        simulation_results = load_exodus_results(run_info)
        # Make the result self-contained, so nothing has to stay on disk:
        # the fields are already loaded; add GOLEM's CSV output as tables,
        # the input that ran, its console output and block names.
        simulation_results.solver = "golem"
        simulation_results.solver_output = {"golem": transcript}
        simulation_results.input_files = {"wbgeo.i": input_path.read_text(encoding="utf-8")}
        simulation_results.solver_tables = _read_solver_tables(output)
        simulation_results.block_names = {
            **_builder_block_names(problem), **simulation_results.block_names,
        }
        # The mesh frame lets a later simulation take values from this one.
        mesh = getattr(problem, "mesh_results", None)
        frame = getattr(mesh, "hierarchy_world_to_frame", None) if mesh is not None else None
        simulation_results.mesh_world_to_frame = None if frame is None else np.asarray(frame, dtype=float)
        if earlier_values is not None:
            simulation_results.earlier_results_source = earlier_values.source()
        if not simulation_results.nodes_by_time:
            raise RuntimeError(
                f"The GOLEM Exodus file at {result_file} contained no readable time steps."
            )
        logger.info("Loaded %d GOLEM time step(s).", len(simulation_results.nodes_by_time))
        return simulation_results
    finally:
        if container_created:
            removed = subprocess.run(
                [docker, "rm", "-f", container_name],
                text=True, capture_output=True, check=False,
            )
            if removed.returncode:
                logger.warning(
                    "Could not remove temporary GOLEM container %s: %s",
                    container_name,
                    (removed.stdout + removed.stderr).strip(),
                )
        if temporary:
            shutil.rmtree(run_dir, ignore_errors=True)
