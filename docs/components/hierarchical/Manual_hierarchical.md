# Hierarchical Meshing and Simulation

Hierarchical meshing and simulation couples a **large (outer) model** with a **small (inner) model**. First, WBGeo generates two nested meshes with different spatial extents and identifies sampling nodes in the larger mesh, defined as nodes located either near the boundaries of the smaller mesh or within its interior. Next, a GOLEM custom simulation is run on the large mesh; its results are sampled and interpolated to the small mesh to provide boundary conditions and initial state. Finally, another GOLEM custom simulation is run on the small mesh. The small-model simulation may be continued in a later run using an appropriate restart configuration.
## Concepts

The hierarchical workflow is based on two spatial levels:

-   **Mesh 1** is the larger or outer mesh. Its extent is defined when generating `mesh1`.
-   **Mesh 2** is the smaller or inner mesh. Its extent is defined when generating `mesh2`.

The two meshes are generated independently. They can use the same geological
input or separate outer and inner structural models for all three mesh types (implicit structured mesh, explicit structured mesh,  and explicit unstructured mesh). 

For explicit unstructured hierarchical meshing, different rotations and translations can be applied independently to mesh1 and mesh2. The boundary and initial-state nodes selected from mesh1 are stored in both coordinate frames: the large-mesh coordinate frame (big_frame) and the small-mesh coordinate frame (small_frame). Each stored node is represented by its mesh1 node index and corresponding X, Y, and Z coordinates.

------------------------------------------------------------------------
## Hierarchical Mesh Generation

### 1. Create the two meshes independently

Generate each mesh with its normal mesh generator, then calculate the sampling-node mapping:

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
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
```

`hierarchical_mesh()` accepts two existing `MeshResults` objects and returns
only the sampling-node dictionary. It does not generate or modify either mesh.
The inner domain must be completely contained in the outer domain, and the
outer domain must have a strictly larger volume. The updated mesh generators
record `hierarchy_extent` and `hierarchy_world_to_frame` for coordinate matching.
Regenerate older meshes if these metadata are unavailable.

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
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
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
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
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
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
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
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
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
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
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
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
```

Implicit structured example:

```python
mesh1 = create_implicit_structured_mesh(
    geomodel_result=outer_structural_model_result,
)
mesh2 = create_implicit_structured_mesh(
    geomodel_result=inner_structural_model_result,
)
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
```

------------------------------------------------------------------------

### Boundary and initial-state output structure

`hierarchical_mesh()` returns one dictionary:

``` python
nodes_bcs = hierarchical_mesh(mesh1, mesh2)
```

The returned dictionary contains two categories of sampling nodes selected from `mesh1`:

- **Boundary nodes:** Nodes nearest the six boundary faces of `mesh2`.
- **Initial-state nodes:** All nodes located inside the extent of `mesh2`.

Both categories are stored in the large-mesh coordinate frame (`big_frame`)
and the small-mesh coordinate frame (`small_frame`). Each array contains
four columns: `NodeID, X, Y, Z`. The node IDs refer to the same `mesh1`
nodes in both coordinate frames.


The sampling nodes and coordinate-transformation parameters are returned
in `nodes_bcs`. CSV and JSON files are written by the mesh exporters,
as described in **Export**.

During hierarchical simulation, sampled field values can be saved as seven
CSV files per coordinate frame: `hierarchy_left.csv`, `hierarchy_right.csv`,
`hierarchy_front.csv`, `hierarchy_back.csv`, `hierarchy_bottom.csv`,
`hierarchy_top.csv`, and `hierarchy_inside.csv`. The latter contains
interior field values used to establish the initial state of the small model.
These simulation CSV files contain coordinates and field values, rather than
only mesh node IDs and coordinates.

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

Each exporter saves both hierarchy meshes, the boundary and initial-state
sampling nodes, and the coordinate-transformation parameters when the complete
`nodes_bcs` dictionary is supplied. Each coordinate-frame subdirectory
(`big_frame/` and `small_frame/`) contains six boundary-node CSV files
and one initial-state sampling-node file (`inside_nodes.csv`). All node
CSV files contain four columns: `NodeID, X, Y, Z`. The transformation
parameters are saved separately in `transformation_parameters.json`.

Example with Exodus:

``` python
mesh1_exodus = "mesh1r.exo"
mesh2_exodus = "mesh2r.exo"
boundary_nodes_file = "boundary_nodesr"

export_meshes_exodus(
    mesh1,
    mesh2,
    nodes_bcs,
    mesh1_exodus,
    mesh2_exodus,
    boundary_nodes_file,
    mesh_type="unstr",  # Exodus exporter default; select the appropriate type
)
```

With the current `nodes_bcs` structure, the exported files are organised
as follows:

``` text
mesh1r.exo
mesh2r.exo
boundary_nodesr/
    big_frame/
        left_boundary_nodes.csv
        right_boundary_nodes.csv
        front_boundary_nodes.csv
        back_boundary_nodes.csv
        bottom_boundary_nodes.csv
        top_boundary_nodes.csv
        inside_nodes.csv
    small_frame/
        left_boundary_nodes.csv
        right_boundary_nodes.csv
        front_boundary_nodes.csv
        back_boundary_nodes.csv
        bottom_boundary_nodes.csv
        top_boundary_nodes.csv
        inside_nodes.csv
    transformation_parameters.json
```
The CSV files contain the IDs and coordinates (`NodeID, X, Y, Z`) of the
boundary and initial-state sampling nodes selected from `mesh1`, expressed
in both the large-mesh (`big_frame`) and small-mesh (`small_frame`)
coordinate systems. The `transformation_parameters.json` file contains
the coordinate-transformation matrices relating the original coordinate
system and the final coordinate systems of both meshes.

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

The corresponding Workbench inspector is **Inspect Hierarchical Meshes 3D**, implemented by `inspect_hierarchical_meshes_3d(mesh1, mesh2, geomodel_result)`.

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
## Hierarchical Simulation with GOLEM

Hierarchical simulation allows boundary conditions and initial-state values for the small model (mesh2) to be obtained from the simulation results of the large model (mesh1). The relevant field values are transferred and interpolated onto the small mesh. Both simulations are performed using GolemCustomBuilder and run_simulation_golem().

### Prerequisites and inputs

To start the hierarchical simulation, first generate the two hierarchical
meshes (`mesh1` and `mesh2`) and the corresponding boundary and initial-state
sampling nodes (`nodes_bcs`).

Prepare a GOLEM input file for each model, defining the physics, material
properties, boundary conditions, initial conditions and solver settings
according to the simulation requirements.

The simulation requires Docker and access to the GOLEM image.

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


### 1. Run the large-model simulation

Run the simulation on `mesh1` using a GOLEM custom builder. Pass
`nodes_bcs` through `hierarchy_sample_nodes` and specify the field variables
to be sampled using `sample_variables`. The output consists of the complete
large-model simulation results and sampled field values at the boundary
and initial-state sampling nodes.

```python
outer_input_path = "large_model.i"
with open(outer_input_path, "r", encoding="utf-8") as f:
    outer_input = f.read()

outer_results = run_simulation_golem(
    problem=GolemCustomBuilder(
        input_file_contents=outer_input,
        input_file_path=outer_input_path,
        mesh1=mesh1,
        geomodel_result=outer_structural_model_result,
        hierarchy_sample_nodes=nodes_bcs,
        sample_variables=["pore_pressure", "temperature"],
    ),
    image_name=golem_image,
    workspace_dir=golem_workspace,
    output_dir="large_model_output/",
    nproc=4,
    stream_output=True,
)
```

### CSV datasets for big and small coordinate frames

The sampled simulation results are represented in both coordinate frames,
with one CSV file for each of the six boundary faces and one for the
initial-state sampling nodes. The corresponding file organisation is:

```text
big_frame/
    hierarchy_left.csv
    hierarchy_right.csv
    hierarchy_front.csv
    hierarchy_back.csv
    hierarchy_bottom.csv
    hierarchy_top.csv
    hierarchy_inside.csv
small_frame/
    hierarchy_left.csv
    hierarchy_right.csv
    hierarchy_front.csv
    hierarchy_back.csv
    hierarchy_bottom.csv
    hierarchy_top.csv
    hierarchy_inside.csv
```

For example, when sampling pore pressure and temperature, the CSV header is:

```csv
x,y,z,pore_pressure,temperature
```

The field columns depend on the selected simulation variables. The six face
files contain boundary sampling results, while `hierarchy_inside.csv`
contains initial-state sampling results. Before interpolation, the sampled
locations belong to `mesh1`, even when expressed in `small_frame`.

These field-value CSVs differ from the mesh-node CSV files described in
**Export**, which contain node IDs and coordinates rather than simulation
results. 

### 2. Interpolate results to the small mesh

The boundary and initial-state sampling nodes of `mesh1` generally do not
coincide with the nodes of `mesh2`. The next step is interpolating the selected fields onto the
boundary and interior nodes of `mesh2` to obtain the boundary conditions
and initial state for the small model.

Use `transfer_golem_exodus_to_mesh2()` with the large-model Exodus output,
the small mesh and the hierarchy-node mapping:

```python
hierarchy_csv_dir = "large_model_output/small_frame_trans/"

transfer_golem_exodus_to_mesh2(
    mesh2=mesh2,
    nodes_bcs=nodes_bcs,
    mesh1_exodus="large_model_output/wbgeo_out.e",
    output_dir=hierarchy_csv_dir,
    variables=("pore_pressure", "temperature"),
)
```

Ensure that the large-model simulation has completed and that its Exodus
output exists. The interpolated results are saved as separate CSV files
for boundary conditions (BC) and initial conditions (IC) in the final
coordinate system of `mesh2`.

For pore pressure and temperature, the output file organisation is:

```text
small_frame_trans/
    BC_left.csv
    BC_right.csv
    BC_front.csv
    BC_back.csv
    BC_bottom.csv
    BC_top.csv
    IC_pressure.csv
    IC_temperature.csv
```

**Boundary-condition files**

One CSV file is generated for each of the six boundary faces of `mesh2`.
Each file contains the coordinates of the corresponding boundary nodes
and the interpolated values of all selected field variables.

For pore pressure and temperature, the CSV format is:

```csv
# x,y,z,pore_pressure,temperature
```

**Initial-condition files**

One CSV file is generated for each selected field variable. Each file
contains the coordinates of all nodes of `mesh2`, including boundary
nodes, and the corresponding interpolated values.

The format of `IC_pressure.csv` is:

```csv
# x,y,z,pore_pressure
```

The format of `IC_temperature.csv` is:

```csv
# x,y,z,temperature
```

The number of initial-condition files depends on the number of selected
field variables, while the number of boundary-condition files is always
six. These CSV files are used as auxiliary input files for the subsequent
small-model simulation.

### 3. Run the small-model simulation

Run a second GOLEM custom builder using `mesh2`. The small-model input
file must define how the interpolated field values are used as boundary
conditions and initial conditions. Pass the directory containing the
transferred CSV files through `auxiliary_files_dir`.

```python
inner_input_path = "small_model.i"
with open(inner_input_path, "r", encoding="utf-8") as f:
    inner_input = f.read()

inner_results = run_simulation_golem(
    problem=GolemCustomBuilder(
        input_file_contents=inner_input,
        input_file_path=inner_input_path,
        mesh2=mesh2,
        geomodel_result=inner_structural_model_result,
        auxiliary_files_dir=hierarchy_csv_dir,
    ),
    image_name=golem_image,
    workspace_dir=golem_workspace,
    output_dir="small_model_output/",
    nproc=4,
    stream_output=True,
)
```

### 4. Restart or continue the small-model simulation (optional)

If required, run another GOLEM custom builder on `mesh2`, restarting from
the previous small-model solution. This allows the small-model simulation
to continue into a subsequent simulation stage without repeating the
large-model simulation. Configure the new GOLEM input for restart, use the corresponding restart files from the previous small-model
simulation, and run the simulation on `mesh2` using `GolemCustomBuilder`
and `run_simulation_golem()` . 

> **Note:** Examples of the three-step hierarchical simulation workflow
> (without restart) and the four-step workflow (with restart) can be
> found in `synthetic_examples/model1` and
> `case_studies/Groß_Schoenebeck`, respectively.

------------------------------------------------------------------------
## Workflow

The following diagram summarises the hierarchical meshing and simulation
workflow, from generating the two nested meshes to interpolating the
large-model results and running the small-model simulation, with an
optional restart or continuation stage.



```text
One structural model ──┬──> mesh1 (large extent)
                      └──> mesh2 (small extent)
           OR
Outer structural model ───> mesh1 (large extent)
Inner structural model ───> mesh2 (small extent)

mesh1 + mesh2
          │
          ▼
hierarchical_mesh(mesh1, mesh2) → nodes_bcs
          │
          ▼
mesh1 + boundary/inside sampling nodes
          │
          ▼
GOLEM custom builder: large-model simulation
          │
          ├──> complete large-model results
          └──> sampled boundary + initial-state results
                         │
                         ▼
             interpolation onto mesh2 nodes
                         │
                         ▼
          boundary-condition + initial-state CSVs
                         │
                         ▼
GOLEM custom builder: small-model simulation
                         │
                         ▼
          small-model results ──> optional restart/continuation
```
