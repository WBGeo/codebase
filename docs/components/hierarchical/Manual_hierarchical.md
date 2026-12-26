# Hierarchical Meshing and Simulation

Hierarchical meshing and simulation couples a **large (outer) model** with a **small (inner) model**. First, WBGeo generates two nested meshes with different spatial extents. Next, a simulation is run on the large mesh. Its results are connected to the problem builder of the small model, which evaluates them at the nodes of the small mesh and uses them as boundary values and/or initial state. Finally, the simulation is run on the small mesh. This works with GOLEM and SfePy, with generated and custom problems, in scripts and in the Workbench. The small-model simulation may be continued in a later run using an appropriate restart configuration.
## Concepts

The hierarchical workflow is based on two spatial levels:

-   **Mesh 1** is the larger or outer mesh. Its extent is defined when generating `mesh1`.
-   **Mesh 2** is the smaller or inner mesh. Its extent is defined when generating `mesh2`.

The two meshes are generated independently. They can use the same geological
input or separate outer and inner structural models for all three mesh types (implicit structured mesh, explicit structured mesh,  and explicit unstructured mesh). 

For explicit unstructured hierarchical meshing, different rotations and translations can be applied independently to mesh1 and mesh2. Each mesh records its coordinate frame (`hierarchy_world_to_frame`), and every simulation result records the frame of the mesh it ran on, so values can be transferred between differently rotated meshes.

------------------------------------------------------------------------
## Hierarchical Mesh Generation

### 1. Create the two meshes independently

Generate each mesh with its normal mesh generator:

```python
mesh1 = create_unstructured_mesh_data(
    geomodel_result=structural_model_result,
    mesh_size=70,
    hierarchy_level=1,
)
mesh2 = create_unstructured_mesh_data(
    geomodel_result=structural_model_result,
    extent=[300, 900, 200, 900, 100, 800],
    mesh_size=40,
    hierarchy_level=2,
)
```

The inner domain must be completely contained in the outer domain (the problem
builders check this when the outer results are connected). The mesh generators
record `hierarchy_extent` and `hierarchy_world_to_frame` for coordinate matching.

The `MeshResults` Pydantic model must declare these two optional fields
(in the class itself, not in the `MeshType` enum):

```python
hierarchy_extent: Optional[np.ndarray] = None
hierarchy_world_to_frame: Optional[np.ndarray] = None
```

Omitting `extent` uses the normal generator's full-domain default. Explicit
extents use `[xmin, xmax, ymin, ymax, zmin, zmax]`. The unstructured generator
also supports oriented boxes defined by eight three-dimensional corner points.
Use the same original coordinate system for both geological inputs.

### Implicit structured hierarchical mesh

```python
mesh1 = create_implicit_structured_mesh(
    geomodel_result=structural_model_result,
)
mesh2 = create_implicit_structured_mesh(
    geomodel_result=structural_model_result,
    extent=[300, 900, 200, 900, 100, 800],
)
```

Resolution follows the structural-model grid. The `hierarchy_level` parameter
is not needed for implicit or explicit structured meshes.

### Explicit structured hierarchical mesh

Set `refinement_data` and `mesh_division` independently for each mesh:

```python
mesh1 = create_structured_mesh_data(
    geomodel_result=structural_model_result,
    refinement_data=outer_refinement,
    mesh_division=outer_mesh_devision,
)
mesh2 = create_structured_mesh_data(
    geomodel_result=structural_model_result,
    extent=[300, 900, 200, 900, 100, 800],
    refinement_data=inner_refinement,
    mesh_division=inner_mesh_devision,
)
```

### Explicit unstructured hierarchical mesh

Each call accepts its own `mesh_size`, `curve_mesh_size`, `refinement`,
engineering objects and rotation/translation parameters. Set `hierarchy_level=1`
for the outer mesh and `hierarchy_level=2` for the inner mesh to enable
hierarchical object selection and clipping. For ordinary non-hierarchical
meshing, omit this optional parameter (default `None`).

### Geological CSV surfaces instead of a structural model

Load the geological surfaces once and pass the resulting object to both mesh
generators:

```python
csv_model = load_csv_surface_coordinates(surface_csv_dir)
mesh1 = create_unstructured_mesh_data(
    geomodel_result=csv_model,
    extent_z=[-1000, 1000],
    mesh_size=30,
    curve_mesh_size=5,
    mapping_litho="none",
    hierarchy_level=1,
)
mesh2 = create_unstructured_mesh_data(
    geomodel_result=csv_model,
    extent=[300, 900, 200, 900, 100, 800],
    mesh_size=20,
    curve_mesh_size=5,
    mapping_litho="none",
    rotation_angle=45,
    hierarchy_level=2,
)
```

When the outer extent is inferred from CSV surfaces, `extent_z` replaces the
inferred Z limits with absolute model coordinates, not extension lengths.
For example, `extent_z=[-4, 5]` replaces an inferred Z range of `[-7, 10]`.
The limits must be finite and increasing. An explicit `extent` takes precedence.
Ensure that the chosen inner extent fits within the resolved outer extent,
including its X and Y limits.

The hierarchical explicit unstructured workflow can also receive the same
engineering and geometric objects used by the standard explicit unstructured
mesher:

-   `wells`
-   `sources`
-   `shafts`
-   `extra_planes`
-   `ellipses`
-   `triangulations`

Engineering objects are clipped to the extent of each hierarchy level
before that mesh is generated. This allows the same physical object to
cross the boundary of the smaller inner mesh.

#### Engineering-object file formats for the two hierarchy levels

There are two ways to provide engineering objects in hierarchical
explicit unstructured meshing, depending on whether the two meshes should contain
the same objects or different objects.

**Same engineering objects in both meshes.** If `mesh1` and `mesh2` should
use the same wells, sources, shafts, extra planes, ellipses, or
triangulations, use the same engineering-object CSV formats described for
the standard explicit unstructured mesh. No hierarchy-assignment column is needed.
Load the objects in the normal way and pass them to both mesh generators,
with `hierarchy_level=1` and `hierarchy_level=2` respectively. Each generator
clips the objects to its own extent where required.

**Different engineering objects in the two meshes.** If an engineering
object should belong only to one hierarchy level, use the hierarchical
form of the engineering-object input. Add one final column to the normal
engineering-object data to specify the mesh to which the object belongs:

- `1` assigns the object to the outer mesh (`mesh1`).
- `2` assigns the object to the inner mesh (`mesh2`).

The ordinary columns for the object remain unchanged; the hierarchy value
is appended as the last column. For example, the standard well format is
`wellid, x, y, z`. A hierarchical well file adds the mesh assignment as a
fifth value:

``` text
# wellid, x, y, z, mesh
1, 400, 400, 400, 1
1, 400, 400, 500, 1
1, 400, 400, 400, 2
1, 400, 400, 500, 2
```

Here, the first two rows define well `1` for `mesh1`, while the last two
rows define well `1` for `mesh2`. 

When this hierarchy-assignment column is present, load the file with
`key_hierarchical=True`, for example:

``` python
hierarchical_wells = load_wells_from_csv(
    engineering_objects_dir + "model_1_wells_hierarchical.csv",
    key_hierarchical=True,
)
```

The same principle applies to the other supported engineering-object
loaders: retain the normal explicit unstructured-mesh object columns and append the
hierarchy assignment when different objects are required for `mesh1` and
`mesh2`. If both meshes should receive the same objects, the additional
column and `key_hierarchical=True` are unnecessary.

Example with hierarchical engineering objects, refinement, and a
separate rotation for the inner mesh:

``` python
engineering_objects_dir = (
    cwd + "/examples/synthetic_examples/model1/input_data/engineering_objects/"
)

# Load engineering objects in hierarchical mode.
hierarchical_wells = load_wells_from_csv(
    engineering_objects_dir + "model_1_wells_hierarchical.csv",
    key_hierarchical=True,
)

hierarchical_sources = load_sources_from_csv(
    engineering_objects_dir + "model_1_sources_hierarchical.csv",
    key_hierarchical=True,
)

hierarchical_mining_shafts = load_shafts_from_csv(
    engineering_objects_dir + "model_1_shafts_hierarchical.csv",
    key_hierarchical=True,
)

hierarchical_ellipses = load_ellipses_from_csv(
    engineering_objects_dir + "model_1_ellipses_hierarchical.csv",
    key_hierarchical=True,
)

hierarchical_extra_planes = load_planes_from_csv(
    engineering_objects_dir + "model_1_planes_hierarchical.csv",
    key_hierarchical=True,
)

hierarchical_triangulation_files = (
    engineering_objects_dir + "seismic_plane_new_offset_0_hierarchical.csv",
    engineering_objects_dir + "seismic_plane_new_offset_1_hierarchical.csv",
)

hierarchical_triangulations = load_triangulations_planes_from_csv(
    hierarchical_triangulation_files,
    key_hierarchical=True,
)

# Refinement.
refinement = Refinement()
refinement.wells = LinearWellRefinement(
    SizeMin=10.0, SizeMax=90.0, DistMin=30.0, DistMax=100.0
)
refinement.sources = LinearSourceRefinement(
    SizeMin=10.0, SizeMax=90.0, DistMin=30.0, DistMax=100.0
)
refinement.shafts = LinearShaftRefinement(
    SizeMin=10.0, SizeMax=90.0, DistMin=30.0, DistMax=100.0
)
refinement.ellipses = EllipseRefinement(
    SizeMin=15.0, SizeMax=80.0, DistMin=30.0, DistMax=80.0
)
refinement.extraplanes = ExtraPlaneRefinement(
    SizeMin=15.0, SizeMax=80.0, DistMin=20.0, DistMax=60.0
)
refinement.triangulations = TriangulationRefinement(
    SizeMin=15.0, SizeMax=90.0, DistMin=50.0, DistMax=100.0
)

mesh1 = create_unstructured_mesh_data(
    geomodel_result=structural_model_result,
    mesh_size=30,
    hierarchy_level=1,
    wells=hierarchical_wells,
    sources=hierarchical_sources,
    shafts=hierarchical_mining_shafts,
    ellipses=hierarchical_ellipses,
    extra_planes=hierarchical_extra_planes,
    triangulations=hierarchical_triangulations,
    curve_mesh_size=5,
    refinement=refinement,
)
mesh2 = create_unstructured_mesh_data(
    geomodel_result=structural_model_result,
    extent=[300, 900, 200, 900, 100, 800],
    mesh_size=20,
    hierarchy_level=2,
    rotation_angle=45,
    wells=hierarchical_wells,
    sources=hierarchical_sources,
    shafts=hierarchical_mining_shafts,
    ellipses=hierarchical_ellipses,
    extra_planes=hierarchical_extra_planes,
    triangulations=hierarchical_triangulations,
    curve_mesh_size=5,
    refinement=refinement,
)
```

Both calls receive the same loaded hierarchical CSV data. Each selects its
own hierarchy key and clips the selected objects before meshing. The inner
mesh has a finer target resolution and a separate 45-degree rotation.

### Two separate structural models (all three mesh types)

Pass the respective geological model directly to each mesh generator. Omit
`extent` to use each model's complete extent. The containment and volume
requirements still apply.

Explicit unstructured example:

```python
mesh1 = create_unstructured_mesh_data(
    geomodel_result=outer_structural_model_result,
    mesh_size=40,
    curve_mesh_size=5,
    hierarchy_level=1,
)
mesh2 = create_unstructured_mesh_data(
    geomodel_result=inner_structural_model_result,
    mesh_size=15,
    curve_mesh_size=5,
    hierarchy_level=2,
)
```

Explicit structured example:

```python
mesh1 = create_structured_mesh_data(
    geomodel_result=outer_structural_model_result,
    refinement_data=outer_refinement,
    mesh_division=outer_mesh_devision,
)
mesh2 = create_structured_mesh_data(
    geomodel_result=inner_structural_model_result,
    refinement_data=inner_refinement,
    mesh_division=inner_mesh_devision,
)
```

Implicit structured example:

```python
mesh1 = create_implicit_structured_mesh(
    geomodel_result=outer_structural_model_result,
)
mesh2 = create_implicit_structured_mesh(
    geomodel_result=inner_structural_model_result,
)
```

------------------------------------------------------------------------

------------------------------------------------------------------------
## Export

Hierarchical meshes can be exported in the following formats:

-   ABAQUS
-   ANSYS
-   Exodus
-   FEFLOW
-   Gmsh
-   VTK
-   VTM
-   VTU

Each exporter saves both hierarchy meshes. The third argument
(`boundary_nodes`) is optional: with `None`, only the two meshes are written.
With `transfer_points(mesh1, mesh2)` (from
`core.simulation_components.earlier_results`), the exporter also writes the
points where a simulation of mesh1 has to be sampled for mesh2: the nodes of
mesh2, per face (`<face>_boundary_nodes.csv`) and all of them
(`inside_nodes.csv`), in mesh1's frame (`big_frame/`) and in mesh2's own
(`small_frame/`), columns `NodeID, X, Y, Z` (NodeID: node index in mesh2), plus
`transformation_parameters.json`. See
[Running a level outside WBGeo](#running-a-level-outside-wbgeo).

Example with Exodus:

``` python
export_meshes_exodus(
    mesh1,
    mesh2,
    None,
    "mesh1r.exo",
    "mesh2r.exo",
    mesh_type="unstr",  # Exodus exporter default; select the appropriate type
)
```

------------------------------------------------------------------------
## Visualisation and Inspection

### WBGeo/PyVista visualisation

`plot_hierarchical_meshes_3d()` displays the two hierarchy levels side
by side. Mesh 1 is shown as the larger mesh and Mesh 2 as the smaller
mesh.

Example:

``` python
plot_hierarchical_meshes_3d(
    mesh1,
    mesh2,
    structural_model_result,
    show_plotter=True,
    link_views=True,
    volume_opacity=1.0,
    show_block_controls=True,
)
```

The viewer uses two PyVista subplots, one for each hierarchy level. Blocks are grouped as volumes, surfaces, lines and vertices, with individual visibility controls.

`enable_inspection=True` (the default) enables interactive mesh inspection. In point-picking mode, users can inspect node IDs, coordinates, associated blocks and available point data. Cell inspection provides information about cell IDs, cell types, cell centres, associated point IDs and available cell data.

Use `volume_opacity` below 1 to make internal geometry easier to see. `link_views` controls whether the two cameras move together.

This viewer is available in scripts only. In the Workbench, inspect each mesh with its own mesh inspectors.

### ParaView visualisation (only in codebase)

After exporting the two meshes to Exodus, both files can be opened in
the same ParaView session:

``` python
open_hierarchical_exodus_in_paraview(
    mesh1_exodus=mesh1_exodus,
    mesh2_exodus=mesh2_exodus,
    paraview_executable=(
        "/Applications/ParaView-5.12.0.app/"
        "Contents/MacOS/paraview"
    ),
)
```

The two meshes appear as separate sources in ParaView's Pipeline
Browser, where their blocks and visibility can be controlled
independently.

ParaView must be installed and accessible through the system `PATH`, or its
executable path can be supplied explicitly. The launcher checks that both
Exodus files exist and starts the **desktop ParaView application**. 

------------------------------------------------------------------------
## Hierarchical Simulation

The small model (mesh2) takes its boundary values and/or initial state from
the results of the large model (mesh1). Every problem builder has the same
optional input for this:

| Builder | Input | How the values are used |
|---|---|---|
| Build GOLEM Hydrothermal Problem / `GolemHydrothermalProblemBuilder` | `earlier_results` (Workbench) / `earlier_values` (script) | fixed values on all six faces (instead of `p_top`...`t_bottom`) and/or initial state; GOLEM reads the nodal values from an Exodus file |
| Build SfePy Hydrothermal Problem / `SfepyHydrothermalProblemBuilder` | same | fixed values on all six faces and/or initial temperature (the pressure stage is steady state) |
| Build GOLEM Custom Problem / `GolemCustomBuilder` | same | the runner writes `files/BC_<face>.csv` and `files/IC_<variable>.csv`; the input file decides how to use them |
| Build SfePy Custom Problem / `SfepyCustomBuilder` | same | the runner writes a `.npz` file and passes its path in `WBGEO_EARLIER_VALUES_FILE` |

Three more inputs select what is used: `earlier_results_use`
(`initial_and_boundary`, `initial_only` or `boundary_only`),
`earlier_results_time` (time step of the earlier results; empty: the last one)
and `earlier_results_variables` (in scripts: `variables=` of
`earlier_values_for_mesh`).

`earlier_results_variables` names the variables to transfer, by their names in
the earlier results (e.g. `pore_pressure`, `temperature`, `disp_x`); empty
transfers all scalar nodal variables. The generated problems use pressure and
temperature (a variable that is not selected keeps the builder's settings, e.g.
only `temperature`: pressure from `p_top` / `p_bottom`); custom inputs get
every transferred variable.

Derived quantities can be transferred too, as long as the earlier simulation
writes them as scalar values at the nodes. Quantities stored per cell, such as
the velocities `vx`, `vy` and `vz` of the generated GOLEM problems, cannot be
transferred, because they have no unique value at the nodes. In a custom GOLEM
file, write such a quantity as a first-order Lagrange `AuxVariable` instead.

Pressure and temperature pass between solvers (GOLEM `pore_pressure` and
`temperature` correspond to SfePy `p` and `T`; `pressure` and `temperature`
select them in both). Other variables keep the earlier solver's names. The
large and small model do not have to use the same solver.

### How the values are computed

When the earlier results are connected, the builder evaluates them at every
node of the small mesh, with the finite elements of the large mesh (first-order
tetrahedra and hexahedra, as both solvers use). This is the same evaluation the
solver itself would do; for GOLEM results it agrees with GOLEM's own point
sampling to about 1e-8 relative. Both meshes' coordinate frames (rotation,
shift) are taken into account. Only the values at the small mesh's nodes are
stored in the problem, so nothing else of the large model has to be kept.

Nodes of the small mesh on a face it shares with the large mesh may lie
outside it by round-off; such nodes are projected onto the large mesh (within
1e-4 of its diagonal). A small mesh that reaches clearly outside the large one
is refused (pre-check in the Workbench, error in scripts).

### Generated problems

```python
outer_results = run_simulation_golem(
    problem=GolemHydrothermalProblemBuilder(mesh_results=mesh1),
    image_name=golem_image, workspace_dir=golem_workspace, nproc=4,
)
inner_values = earlier_values_for_mesh(outer_results, mesh2, use="initial_and_boundary")
inner_results = run_simulation_golem(
    problem=GolemHydrothermalProblemBuilder(
        mesh_results=mesh2,
        earlier_values=inner_values,
    ),
    image_name=golem_image, workspace_dir=golem_workspace, nproc=4,
)
```

With SfePy, pass the same `earlier_values` to `SfepyHydrothermalProblemBuilder`.
In the Workbench, connect the output of **Run GOLEM Simulation** (or **Run SfePy
Simulation**) of the large model to the input `earlier_results` of the small
model's builder.

### Custom GOLEM input

For a custom input, the runner writes the values beside the input file:

```text
files/
    BC_left.csv  BC_right.csv  BC_front.csv  BC_back.csv  BC_bottom.csv  BC_top.csv
    IC_pressure.csv
    IC_temperature.csv
    IC_<variable>.csv     (one per other transferred variable, e.g. IC_disp_x.csv)
```

Each `BC_<face>.csv` holds the nodes of one face of mesh2, each `IC_` file all
nodes; coordinates are in mesh2's coordinate frame. The first line is a header:

```csv
# x,y,z,pore_pressure,temperature
```

(`IC_pressure.csv`: `# x,y,z,pore_pressure`; `IC_temperature.csv`:
`# x,y,z,temperature`.) Other transferred variables follow in the `BC_` files
after temperature, sorted by name (e.g. `# x,y,z,pore_pressure,temperature,disp_x`),
so the columns of pressure and temperature do not move. The input file reads them, for example with
`GolemFunctionInterpolateInSpace` (columns `'0 1 2 3'` for pressure,
`'0 1 2 4'` for temperature) in a `FunctionDirichletBC`, and with
`GolemICFromFile`; see `model1_mesh2_transient_TH.i` in
`examples/synthetic_examples/model1/input_data/simulation_files/`.

```python
inner_results = run_simulation_golem(
    problem=GolemCustomBuilder(
        input_file_contents=inner_input,
        mesh_results=mesh2,
        earlier_values=earlier_values_for_mesh(outer_results, mesh2),
    ),
    image_name=golem_image, workspace_dir=golem_workspace, nproc=4,
)
```

The builder checks the input file against the connected results:

- results connected, but the input reads none of these files: error;
- the input reads files the results do not provide (e.g. `BC_` files with
  `initial_only`): error;
- a `DirichletBC` with a fixed `value` while boundary values are connected:
  warning (check that both do not act on the same faces).

Files of the same name in `auxiliary_files_dir` are replaced by the
transferred values (with a warning).

### Custom SfePy input

The `.npz` file named in the environment variable `WBGEO_EARLIER_VALUES_FILE`
contains `coors` (node coordinates), `p` and/or `T` and any other
transferred variable under its name (values per node),
`face_left` ... `face_top` (node ids per face) and `use`. A custom file that
reads the variable while no results are connected, or connected results that
the file does not read, is an error.

### Limits

- The values are fixed values (Dirichlet) at the nodes and an initial state.
  Fluxes are not transferred, and the transfer is not conservative.
- The coupling is one way: the small model does not change the large one.
- The small model inherits the accuracy of the large one at its boundary. Where
  the large mesh does not resolve a feature (e.g. a thin thermal boundary layer
  or a fault zone), the small model's boundary values carry that error.
- Only nodal values are transferred, by position, at one time step of the
  earlier results (default: the last); time-dependent boundary values are not
  supported. The formations
  and rock properties of the small model come from its own structural model
  and builder settings. If the small model has a formation that the large one
  did not have (e.g. from a finer structural model), the builder warns: the
  transferred values were computed without that rock. The builders also warn
  when a formation of the mesh has no rock properties and gets default values.
- Earlier results must come from first-order volume elements (tetrahedra,
  hexahedra); quadratic elements are refused.

### Running a level outside WBGeo

Large hierarchical models often run on a cluster. Each level can be prepared
in WBGeo and run elsewhere; the values are the same as with the
`earlier_results` input.

**Large model outside WBGeo.** Export mesh1 (**Export Mesh**) and the points of
mesh2 in mesh1's frame (**Export Transfer Points**, in scripts
`write_transfer_points(mesh1, mesh2, folder)` or `transfer_points(mesh1, mesh2)`
as `boundary_nodes` of the exporters above). After the run, either

- sample its solution at `big_frame/*.csv` yourself (e.g. with MOOSE's
  `PointValueSampler`), or
- load its Exodus output with **Load GOLEM Results** (in scripts
  `load_golem_results(path, mesh1)`; connect mesh1, so its frame is known) and
  use the results like those of **Run GOLEM Simulation**, e.g. as
  `earlier_results` of the small model's builder.

**Small model outside WBGeo.** Export mesh2 and the transferred values with
**Export Transferred Values** (in scripts
`write_earlier_values_files(outer_results, mesh2, folder)`): the same
`BC_<face>.csv` / `IC_<variable>.csv` files a custom GOLEM input gets, with
the same options (use, time step, variables). Names follow GOLEM, also for
SfePy results.

```python
from core.simulation_components.earlier_results import write_earlier_values_files, write_transfer_points
from core.simulation_components.simulation_packages.golem.golem_run import load_golem_results

write_transfer_points(mesh1, mesh2, "transfer_points")       # before the large run
outer_results = load_golem_results("cluster_run/outer_out.e", mesh1)
write_earlier_values_files(outer_results, mesh2, "inner_files", variables=["pore_pressure", "temperature"])
```

### PETSc and MOOSE nonlinear convergence settings

Both custom GOLEM input files (`large_model.i` and `small_model.i`, and any
restart input) must define consistent solver settings. `GolemCustomBuilder`
uses the caller-supplied input text; changing the automatically generated
GOLEM builders does not update these custom solver options.

To reproduce the reference solver configuration, set the following parameters
in the existing `[Executioner]` block:

```ini
nl_abs_tol = 1e-4
nl_rel_tol = 1e-8
nl_max_its = 100
```

Where the coupled PETSc solver options are defined, the reference settings are:

```ini
petsc_options = '-snes_ksp_ew'
petsc_options_iname = '-ksp_type -ksp_rtol -ksp_max_it -snes_type -snes_linesearch_type -snes_atol -snes_stol -snes_max_it'
petsc_options_value = 'fgmres 1.0e-12 50 newtonls basic 1.0e-04 0 100'
```

Preserve other preconditioner and physics-specific options. If the existing
MOOSE convergence tolerances are intentional, instead align the corresponding
PETSc values with them (or remove the redundant SNES tolerance options).
Do not change convergence tolerances solely to hide a warning.

If `DefaultNonlinearConvergence` reports `-snes_atol = 0.0001
(nl_abs_tol = 1e-08)` or `-snes_max_it = 100 (nl_max_its = 50)`, inspect the
actual staged `/tmp/wbgeo_golem_run/wbgeo.i` and any explicit convergence
objects. Verify that the effective values agree. The warning indicates that
MOOSE's own convergence check takes precedence; it is not itself proof of a
failed solve.


### Restart or continue the small-model simulation (optional)

If required, run another GOLEM custom builder on `mesh2`, restarting from
the previous small-model solution. This allows the small-model simulation
to continue into a subsequent simulation stage without repeating the
large-model simulation. Configure the new GOLEM input for restart, use the corresponding restart files from the previous small-model
simulation, and run the simulation on `mesh2` using `GolemCustomBuilder`
and `run_simulation_golem()` . 

> **Note:** An example of the hierarchical simulation workflow (without
> restart) is section 6 of `synthetic_examples/model1`; one with restart is
> in `case_studies/Groß_Schoenebeck`.

------------------------------------------------------------------------
## Workflow

The following diagram summarises the hierarchical meshing and simulation
workflow, from generating the two nested meshes to running the small-model
simulation with the large model's results, with an optional restart or
continuation stage.

```text
One structural model ──┬──> mesh1 (large extent)
                      └──> mesh2 (small extent)
           OR
Outer structural model ───> mesh1 (large extent)
Inner structural model ───> mesh2 (small extent)

mesh1 ──> builder (GOLEM or SfePy, generated or custom) ──> run ──> large-model results
                                                                         │
mesh2 ──> builder (GOLEM or SfePy) + earlier_results ◄───────────────────┘
          (values evaluated at mesh2's nodes: boundary values and/or initial state)
                         │
                         ▼
                        run ──> small-model results ──> optional restart/continuation
```
