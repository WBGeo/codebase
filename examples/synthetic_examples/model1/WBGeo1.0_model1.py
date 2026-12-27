"""Synthetic model 1: two stratigraphic groups, no faults, no unconformities.

One of the two detailed examples (with model 2). Run it cell by cell (#%%) from the
repository root; each main section starts with a banner,
each sub-section with a numbered cell title.

Sections (same order as the Workbench components)
  1. Structural modeling: grid, input data, structural frame, structural model
  2. Meshing
     2.1 Plot the meshes (implicit structured, explicit unstructured, explicit structured mesh)
     2.2 Export a mesh (optional)
     2.3 Engineering objects and mesh refinement (optional)
  3. Simulation with GOLEM (requires Docker with the GOLEM image)
     3.1 Rock and fluid properties
     3.2 Generated hydrothermal problem
     3.3 Custom input file
     3.4 Simple reservoir (optional)
     3.5 Simple reservoir from a custom input file (optional)
  4. Alternative: simulation with SfePy (optional)
     4.1 Generated hydrothermal problem
     4.2 Custom input file
  5. Alternative: the model on an Octree Grid (optional)
     5.1 Octree structural model
     5.2 Meshing the octree model (hex, tet, mixed and informed)
     5.2.1 Hexahedral mesh
     5.2.2 Tetrahedral mesh
     5.2.3 Mixed mesh
     5.2.4 Octree-informed structured mesh
     5.3 GOLEM hydrothermal simulations
     5.3.1 Rock and fluid properties
     5.3.2 Custom hydrothermal problem (mixed mesh)
     5.3.3 Generated hydrothermal problem (hex mesh)
     5.3.4 Generated hydrothermal problem (tet mesh)
     5.3.5 Generated hydrothermal problem (octree-informed mesh)
"""

# Uncomment the two lines below to enable detailed log output from all WBGeo components.
# import logging
# logging.basicConfig(level=logging.DEBUG)

# Importing necessary libraries
import pandas as pd
import numpy as np
import os

from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid, OctreeGrid

from core.object_components import InputData_StructuralElements
from core.structural_modeling_components import general
from core.structural_modeling_components.structural_modeling_visualization.structural_modeling_visualization import (
    plot_structural_model_2D, plot_structural_model_3D, plot_input_data_3D)

from core.meshing_components.explicit.structured.mesh_data import create_structured_mesh_data
from core.meshing_components.explicit.unstructured.mesh_data import create_unstructured_mesh_data, \
    load_wells_from_csv, load_shafts_from_csv, load_sources_from_csv, load_planes_from_csv, \
    load_ellipses_from_csv, load_triangulations_planes_from_csv
from core.meshing_components.explicit.unstructured.refinement_mesh import (
    Refinement, LinearWellRefinement, FunctionWellRefinement, LinearSourceRefinement, FunctionSourceRefinement,
    LinearShaftRefinement, FunctionShaftRefinement, FaultRefinement, EllipseRefinement, TriangulationRefinement,
    ExtraPlaneRefinement, GeneralRefinement)
from core.meshing_components.meshing_visualization.meshing_visualization import plot_mesh_3d
from core.meshing_components.implicit.export_implicit import create_implicit_structured_mesh
from core.meshing_components.implicit.implic_octree import create_octree_mesh
from core.meshing_components.mesh_format.mesh_export import (
    export_mesh_results_to_exodus, export_mesh_results_to_vtu,
    export_mesh_results_to_vtk, export_mesh_results_to_feflow,
    export_mesh_results_to_gmsh, export_mesh_results_to_stl,
    export_mesh_results_to_vtm, export_mesh_results_to_ansys,
    export_mesh_results_to_abaqus)

from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
    SfepyHydrothermalProblemBuilder, SfepyCustomBuilder, RockUnitProperties, FluidProperties,
    enumerate_rock_units)
from core.simulation_components.simulation_packages.sfepy.sfepy_run import run_simulation_sfepy
from core.simulation_components.simulation_packages.golem.golem_model_builder import (
    GolemHydrothermalProblemBuilder,
    GolemCustomBuilder, GolemSimpleReservoirBuilder)
from core.simulation_components.simulation_packages.golem.golem_run import run_simulation_golem
from core.simulation_components.simulation_packages.simulation_export import export_simulation_results
from core.simulation_components.simulation_visualization.simulation_visualization import (
    plot_variable_at_a_time, plot_cross_section_2D, plot_builder_materials, plot_variable_time_series)

cwd = os.getcwd()

# ==============================================================================
#%% 1. Structural modeling
# ==============================================================================

# Create a grid for the model
grid = RegularGrid(
    extent=(0, 1000, 0, 1000, 0, 1000),
    resolution=(50, 50, 50)
)

#%% 1.1 Input data

# Create input data for the structural elements
data_elements = InputData_StructuralElements(name='Model_1',
                                             mapping_object={"Strat_Series1": ('rock2', 'rock1')},
                                             surface_points=pd.read_csv(
                                                 cwd + "/examples/synthetic_examples/model1/input_data/geological_data/model1_surface_points_df.csv"),
                                             orientations=pd.read_csv(
                                                 cwd + "/examples/synthetic_examples/model1/input_data/geological_data/model1_orientations_df.csv")
                                             )

# Plot input data without model context
plot_input_data_3D(data_elements)

#%% 1.2 Structural frame

# Create a StructuralFrame
frame = general.build_structural_frame(input_data_elements=data_elements,
                                       grid=grid
                                       )

frame.detailed_report()

# Plot the input data (2D and 3D possible)
plot_structural_model_2D(frame)
plot_structural_model_3D(frame)

#%% 1.3 Interpolation settings (optional)

# Set another interpolation method per group
# frame["Strat_Series1"].set_interpolation_method("Ordinary Kriging")

# Configure interpolation parameters if needed (available parameters depend on the interpolation method)
# frame["Strat_Series1"].configure_interpolation_params()

# frame.detailed_report()

#%% 1.4 Structural model

# Compute structural model result
structural_model_result = general.compute_structural_model(
    frame,
    extract_meshes=True,
    verbose=True,
)

# Plot the results (2D and 3D possible)
plot_structural_model_2D(structural_model_result.structural_frame)
plot_structural_model_3D(structural_model_result.structural_frame, show_surface_meshes=True)

# Optional: Plotting age masks and scalar fields
# frame.plot_scalar_field_section(group_nr=0, axis='y', index=12)
# frame.plot_age_mask_section(group_nr=0, axis='y', index=12)

# ==============================================================================
#%% 2. Meshing
# ==============================================================================

# Compute 3D meshes based on the structural model result using different meshing approaches

# Implicit structured mesh
mesh_implicit_structured = create_implicit_structured_mesh(geomodel_result=structural_model_result)

# Explicit unstructured mesh
mesh_explicit_unstructured = create_unstructured_mesh_data(
    geomodel_result=structural_model_result,
    mesh_size=30,
    curve_mesh_size=5,
)

# Explicit structured mesh
mesh_explicit_structured = create_structured_mesh_data(
    geomodel_result=structural_model_result,
    refinement_data=[20, 20, 20],
)

#%% 2.1 Plot the meshes

plot_mesh_3d(mesh_implicit_structured, structural_model_result, show_plotter=True)
plot_mesh_3d(mesh_explicit_unstructured, structural_model_result, show_plotter=True)
plot_mesh_3d(mesh_explicit_structured, structural_model_result, show_plotter=True)

#%% 2.2 Export a mesh (optional)

# Optional: Export a mesh, here the structured mesh to Exodus.
# The other exporters work the same way (VTU, VTK, FEFLOW, GMSH, STL, VTM, Ansys, Abaqus).
# Only the Exodus exporter needs the mesh type ('imp', 'str' or 'unstr'), and some formats
# support only some mesh types; see the meshing manual.
# buf = export_mesh_results_to_exodus(mesh_explicit_structured, type='str')
# with open("model1_structured_mesh.exo", "wb") as f:
#     f.write(buf.getvalue())

#%% 2.3 Engineering objects and mesh refinement (optional)

# Optional: Add engineering objects to the unstructured mesh (only works for unstructured meshes)

# Load the engineering objects
# wells = load_wells_from_csv(cwd + "/examples/synthetic_examples/model1/input_data/engineering_objects/model_1_wells.csv")
# shafts = load_shafts_from_csv(cwd + "/examples/synthetic_examples/model1/input_data/engineering_objects/model_1_shafts.csv")
# sources = load_sources_from_csv(cwd + "/examples/synthetic_examples/model1/input_data/engineering_objects/model_1_sources.csv")
# planes = load_planes_from_csv(cwd + "/examples/synthetic_examples/model1/input_data/engineering_objects/model_1_planes.csv")
# ellipses = load_ellipses_from_csv(cwd + "/examples/synthetic_examples/model1/input_data/engineering_objects/model_1_ellipses.csv")
# triangulations = load_triangulations_planes_from_csv((
#     cwd + "/examples/synthetic_examples/model1/input_data/engineering_objects/seismic_plane_new_offset_0.csv",
#     cwd + "/examples/synthetic_examples/model1/input_data/engineering_objects/seismic_plane_new_offset_1.csv"))

# Optional: Refine the mesh around the objects
# refinement = Refinement()
# refinement.wells = LinearWellRefinement(SizeMin=5.0, SizeMax=90.0, DistMin=30.0, DistMax=100.0)
# refinement.shafts = LinearShaftRefinement(SizeMin=5.0, SizeMax=90.0, DistMin=30.0, DistMax=100.0)
# refinement.sources = FunctionSourceRefinement(expression="5 + 75*(1 - exp(-DIST/80))")
# refinement.triangulations = TriangulationRefinement(SizeMin=8.0, SizeMax=90.0, DistMin=50.0, DistMax=100.0)
# refinement.ellipses = EllipseRefinement(SizeMin=10.0, SizeMax=80.0, DistMin=30.0, DistMax=80.0)
# refinement.extra_planes = ExtraPlaneRefinement(SizeMin=10.0, SizeMax=80.0, DistMin=20.0, DistMax=60.0)
# refinement.general = [
#     GeneralRefinement(coordinates=[(500.0, 400.0, 0.0)], SizeMin=1.0, DistMax=70.0),
#     GeneralRefinement(coordinates=[(0.0, 0.0, 0.0), (1000.0, 0.0, 0.0)], expression="2 + 85*(1 - exp(-DIST/100))"),
# ]

# Available refinement types per object:
#
#   wells / sources / shafts:             LinearWellRefinement, FunctionWellRefinement
#                                         LinearSourceRefinement, FunctionSourceRefinement
#                                         LinearShaftRefinement, FunctionShaftRefinement
#
#       Linear refinement:                SizeMin and SizeMax = element sizes
#                                         DistMin and DistMax = transition distances
#
#       Function refinement:              expression = a function using the DIST variable
#
#   faults / ellipses / triangulations:   FaultRefinement, EllipseRefinement, TriangulationRefinement
#   extra planes:                         ExtraPlaneRefinement
#
#                                         SizeMin and SizeMax = element sizes
#                                         DistMin and DistMax = transition distances
#
#   general point / line refinement:      GeneralRefinement
#
#                                         One coordinate = point refinement
#                                         Two coordinates = line-segment refinement
#
#       Linear refinement:                SizeMin = minimum element size at the point or line
#                                         DistMax = distance over which the element size
#                                         increases linearly from SizeMin to mesh_size
#
#       Function refinement:              expression = a function using the DIST variable
#
# The same configuration can also be written as one Refinement(...) call, e.g.
# Refinement(wells=LinearWellRefinement(...), sources=FunctionSourceRefinement(...), ...).

# Explicit unstructured mesh with objects
# mesh_unstructured_with_objects = create_unstructured_mesh_data(
#     geomodel_result=structural_model_result,
#     extent=(0, 1000, 0, 1000, 0, 950),
#     wells=wells,
#     sources=sources,
#     shafts=shafts,
#     triangulations=triangulations,
#     extra_planes=planes,
#     ellipses=ellipses,
#     mesh_size=75,
#     curve_mesh_size=5,
#     refinement=refinement,
#     # gmsh_flag=True,  # also save the original Gmsh configuration (default: False)
#     # mapping_litho='manual',  # 'manual', 'automatic_centers' (default), 'automatic_corners' or 'none'
#     # merge_file=cwd + "/examples/synthetic_examples/model1/input_data/block_groups.csv",  # for mapping_litho='manual'
# )
# plot_mesh_3d(mesh_unstructured_with_objects, structural_model_result, show_plotter=True)

# ==============================================================================
#%% 3. Simulation with GOLEM (requires Docker with the GOLEM image)
# ==============================================================================

# GOLEM runs in a Docker container started from the image below; the run files are kept in
# workspace_dir. Plots accept "T"/"p" as well as GOLEM's own names "temperature"/"pore_pressure".
golem_image = "registry.git.rwth-aachen.de/wbgeo/container-registry/golem:latest"
golem_workspace = os.environ.get("GOLEM_PROJECT_DIR", "./projects")

#%% 3.1 Rock and fluid properties

# One entry per rock unit of the structural model (used by GOLEM and by the SfePy alternative in section 4)
#rock_properties = {
#    "basement": RockUnitProperties(
#        name="basement", porosity=0.10, permeability=1e-13,
#        thermal_conductivity=50, density=3000, heat_capacity=1300,
#    ),
#    "rock1": RockUnitProperties(
#        name="rock1", porosity=0.30, permeability=1e-11,
#        thermal_conductivity=10, density=1000, heat_capacity=800,
#    ),
#    "rock2": RockUnitProperties(
#        name="rock2", porosity=0.20, permeability=1e-12,
#        thermal_conductivity=20, density=2000, heat_capacity=1700,
#    ),
#}
#fluid = FluidProperties(
#    viscosity=1.0e-3,
#    thermal_conductivity=15,
#    density=2000,
#    heat_capacity=1200,
#)

#%% 3.2 GOLEM: generated hydrothermal problem

#golem_problem = GolemHydrothermalProblemBuilder(
#    mesh_results=mesh_explicit_unstructured,
#    geomodel_result=structural_model_result,
#    rock_properties=rock_properties,
#    fluid=fluid,
#    p_top=0.0,
#    p_bottom=1.0e6,
#    t_top=10.0,
#    t_bottom=60.0,
#    end_time=5e11,
#    num_steps=3,
#)

# Check the material assignment before running the solver
#plot_builder_materials(golem_problem)

# Run the simulation (stream_output=True prints GOLEM's output while it runs)
#golem_results = run_simulation_golem(
#    problem=golem_problem,
#    image_name=golem_image,
#    workspace_dir=golem_workspace,
#    nproc=4,
#    stream_output=True,
#)

# Plot the simulation results
#golem_final_time = max(golem_results.nodes_by_time.keys())
#plot_variable_at_a_time(golem_results, "T", time=0, cmap="coolwarm", show_edges=True)
#plot_variable_at_a_time(golem_results, "T", time=golem_final_time, cmap="coolwarm", show_edges=True)
#plot_variable_at_a_time(golem_results, "p", time=golem_final_time, cmap="coolwarm", show_edges=True)
#plot_cross_section_2D(golem_results, "T", origin=(500, 500, 500), normal=(0, 1, 0), cmap="coolwarm")
#plot_variable_time_series(golem_results, "T", point=(500, 500, 500))

# Optional: Export the results (Exodus file, plus input files and solver output)
# buf = export_simulation_results(golem_results, format="exodus")
# with open("model1_golem_results.zip", "wb") as f:
#     f.write(buf.getvalue())

#%% 3.3 GOLEM: custom input file

# Simulate with a hand-written GOLEM input file instead of the generated one (custom problem)
#with open(cwd + "/examples/synthetic_examples/model1/input_data/simulation_files/custom_hydrothermal.i",
#          encoding="utf-8") as f:
#    custom_golem_input = f.read()
#custom_golem_problem = GolemCustomBuilder(
#    input_file_contents=custom_golem_input,
#    mesh_results=mesh_explicit_unstructured,
#    geomodel_result=structural_model_result,
#)
#plot_builder_materials(custom_golem_problem, show_edges=True)
#plot_builder_materials(custom_golem_problem, property_name="porosity_initial")
#custom_golem_results = run_simulation_golem(
#    problem=custom_golem_problem,
#    image_name=golem_image,
#    workspace_dir=golem_workspace,
#    nproc=4,
#    stream_output=True,
#)
#custom_golem_final_time = max(custom_golem_results.nodes_by_time.keys())
#plot_cross_section_2D(custom_golem_results, "T", origin=(500, 500, 500), normal=(0, 1, 0), cmap="coolwarm")

#%% 3.4 GOLEM: simple reservoir (optional)

# Optional: Simulate a simple reservoir with GOLEM.
# The builder meshes the model itself: a doublet of two 100 m fracture planes 200 m apart and a well,
# centred in the model, with injection and extraction at the plane centres. All rock units get the
# same rock properties. The time sequence below reproduces the model 1 benchmark (20 output states).
# reservoir_problem = GolemSimpleReservoirBuilder(
#     geomodel_result=structural_model_result,
#     mesh_size=50.0,
#     curve_mesh_size=5.0,
#     fracture_size=100.0,
#     fracture_spacing=200.0,
#     rock_porosity=0.1,
#     rock_permeability=1.0e-15,
#     rock_density=2.6e3,
#     rock_thermal_conductivity=3.0,
#     rock_heat_capacity=950.0,
#     fracture_porosity=1.0,
#     fracture_aperture=1.0e-4,
#     well_porosity=1.0,
#     well_permeability=3.12e-4,
#     well_scaling_factor=0.05,
#     initial_pressure=1.0e7,
#     initial_temperature=150.0,
#     boundary_pressure=1.0e7,
#     boundary_temperature=150.0,
#     injection_temperature=70.0,
#     injection_rate=3.0,
#     extraction_rate=3.0,
#     time_sequence=[1.0, 86400.0, 604800.0, 2592000.0, 7776000.0, 15552000.0, 31536000.0, 63072000.0,
#                    126144000.0, 315360000.0, 630720000.0, 946080000.0, 1261440000.0, 1576800000.0,
#                    1892160000.0, 2207520000.0, 2522880000.0, 2838240000.0, 3153600014.0],
# )
# plot_builder_materials(reservoir_problem, opacity=0.12)
# plot_builder_materials(reservoir_problem, property_name="rock_porosity", cmap="plasma", opacity=0.25)
# reservoir_results = run_simulation_golem(
#     problem=reservoir_problem,
#     image_name=golem_image,
#     workspace_dir=golem_workspace,
#     output_dir=golem_workspace + "/golem_simple_reservoir_output",  # read by the ParaView state
#     nproc=4,
# )
# plot_cross_section_2D(reservoir_results, "T", origin=reservoir_problem.injection_point, normal=(0, 1, 0), cmap="coolwarm")
# plot_cross_section_2D(reservoir_results, "p", origin=reservoir_problem.injection_point, normal=(0, 1, 0), cmap="coolwarm")
# The ParaView state model1_reservoir_visualisation.pvsm shows the results (see paraview_readme.md).

#%% 3.5 GOLEM: simple reservoir from a custom input file (optional)

# Optional: Simulate the same simple reservoir with GOLEM from a custom input file.
# The mesh is built explicitly with the same geometry as the generated builder above;
# model1_simple_reservoir.i refers to its material blocks.
# reservoir_mesh = create_unstructured_mesh_data(
#     geomodel_result=structural_model_result,
#     extent=(0, 1000, 0, 1000, 0, 1000),
#     extra_planes=[
#         (400.0, 450.0, 450.0, 400.0, 550.0, 450.0, 400.0, 550.0, 550.0, 400.0, 450.0, 550.0),
#         (600.0, 450.0, 450.0, 600.0, 550.0, 450.0, 600.0, 550.0, 550.0, 600.0, 450.0, 550.0),
#     ],
#     wells=[(575.0, 500.0, 490.0, 587.5, 500.0, 495.0, 600.0, 500.0, 500.0, 612.5, 500.0, 505.0,
#             625.0, 500.0, 510.0)],
#     mesh_size=50.0,
#     curve_mesh_size=5.0,
#     refinement=Refinement(
#         wells=LinearWellRefinement(SizeMin=5.0, SizeMax=30.0, DistMin=10.0, DistMax=60.0),
#         extra_planes=ExtraPlaneRefinement(SizeMin=5.0, SizeMax=30.0, DistMin=10.0, DistMax=60.0),
#     ),
# )
# with open(cwd + "/examples/synthetic_examples/model1/input_data/simulation_files/model1_simple_reservoir.i",
#           encoding="utf-8") as f:
#     reservoir_input = f.read()
# custom_reservoir_results = run_simulation_golem(
#     problem=GolemCustomBuilder(
#         input_file_contents=reservoir_input,
#         mesh_results=reservoir_mesh,
#         geomodel_result=structural_model_result,
#     ),
#     image_name=golem_image,
#     workspace_dir=golem_workspace,
#     nproc=4,
# )
# plot_cross_section_2D(custom_reservoir_results, "T", origin=(500, 500, 500), normal=(0, 1, 0), cmap="coolwarm")

# ==============================================================================
#%% 4. Alternative: simulation with SfePy (optional)
# ==============================================================================

# SfePy runs inside the WBGeo Python environment (no Docker needed for the solver itself). The
# simulations use the PETSc solver and need petsc4py (e.g. in Docker). Without it, pass
# linear_solver="iterative" to the generated problem; the custom input files use PETSc themselves.
# The rock and fluid properties are the ones of section 3.1.

#%% 4.1 SfePy: generated hydrothermal problem

# builder = SfepyHydrothermalProblemBuilder(
#     mesh_results=mesh_explicit_unstructured,
#     geomodel_result=structural_model_result,
#     rock_properties=rock_properties,
#     fluid=fluid,
#     include_flow=True,
#     end_time=5e11,
#     num_steps=3,
#     print_linear_residuals=True,
# )

# Check the material assignment before running the solver
# plot_builder_materials(builder)
# plot_builder_materials(builder, property_name="porosity")

# Run the simulation (stream_output=True prints SfePy's output while it runs)
# data_by_time = run_simulation_sfepy(builder, stream_output=True)

# Plot the simulation results
# final_time = max(data_by_time.nodes_by_time.keys())
# plot_variable_at_a_time(data_by_time, "T", time=0, cmap="coolwarm", show_edges=True)
# plot_variable_at_a_time(data_by_time, "T", time=final_time, cmap="coolwarm", show_edges=True)
# plot_variable_at_a_time(data_by_time, "p", time=final_time, cmap="coolwarm", show_edges=True)
# plot_cross_section_2D(data_by_time, "T", origin=(500, 500, 500), normal=(0, 1, 0), cmap="coolwarm")
# plot_variable_time_series(data_by_time, "T", point=(500, 500, 500))

# Optional: Export the results (VTK files with a ParaView collection, plus input files and solver output)
# buf = export_simulation_results(data_by_time, format="vtk")
# with open("model1_sfepy_results.zip", "wb") as f:
#     f.write(buf.getvalue())

#%% 4.2 SfePy: custom input file

# Simulate with a hand-written SfePy input file instead of the generated one (custom problem).
# custom_hydrothermal.py solves the same two-stage problem (pressure, Darcy velocity, heat) as the
# generated builder above; on this mesh it reproduces that result exactly (see the file's docstring).
# with open(cwd + "/examples/synthetic_examples/model1/input_data/simulation_files/custom_hydrothermal.py") as f:
#     custom_input_file_contents = f.read()
# custom_builder = SfepyCustomBuilder(
#     input_file_contents=custom_input_file_contents,
#     mesh_results=mesh_explicit_unstructured,
#     geomodel_result=structural_model_result,
# )
# plot_builder_materials(custom_builder)
# plot_builder_materials(custom_builder, property_name="porosity")
# custom_data_by_time = run_simulation_sfepy(custom_builder, stream_output=True)

# Compare with the generated problem and plot the results
# custom_final_time = max(custom_data_by_time.nodes_by_time.keys())
# print("SfepyHydrothermalProblemBuilder T mean:", data_by_time.node_data_by_time[final_time]["T"].mean())
# print("SfepyCustomBuilder              T mean:", custom_data_by_time.node_data_by_time[custom_final_time]["T"].mean())
# plot_variable_at_a_time(custom_data_by_time, "T", time=custom_final_time, cmap="coolwarm", show_edges=True)
# plot_cross_section_2D(custom_data_by_time, "T", origin=(500, 500, 500), normal=(0, 1, 0), cmap="coolwarm")

# ==============================================================================
#%% 5. Alternative: the model on an Octree Grid (optional)
# ==============================================================================

#%% 5.1 Octree structural model

# Create an octree grid with the same extent as the regular grid
grid_octree = OctreeGrid(
    extent=(0, 1000, 0, 1000, 0, 1000),
    base_resolution=(2, 2, 2),
    max_level=5,
)

# Create a StructuralFrame
frame_octree = general.build_structural_frame(input_data_elements=data_elements,
                                              grid=grid_octree
                                              )

# Compute structural model result
structural_model_result_octree = general.compute_structural_model(
    frame_octree,
    extract_meshes=True,
    verbose=True,
)

# Optional: Plot the structural model
# plot_structural_model_2D(structural_model_result_octree.structural_frame, show_grid=True)
# plot_structural_model_3D(structural_model_result_octree.structural_frame, show_surface_meshes=True)

#%% 5.2 Meshing the octree model

# All four approaches use the same create_octree_mesh() entry point.

#%% 5.2.1 Hexahedral mesh

mesh_octree_hexahedra = create_octree_mesh(
    geomodel_result=structural_model_result_octree,
    mesh_type="hex",
    max_aspect_ratio=2.0,
    max_cells=2_000_000,
)

# Plot the mesh
plot_mesh_3d(mesh_octree_hexahedra, structural_model_result_octree, show_plotter=True)

# Export the mesh to Exodus
buf = export_mesh_results_to_exodus(mesh_octree_hexahedra, type="imp")
with open("octree_hex.exo", "wb") as f:
    f.write(buf.getvalue())
buf.close()

#%% 5.2.2 Tetrahedral mesh

mesh_octree_tetrahedra = create_octree_mesh(
    geomodel_result=structural_model_result_octree,
    mesh_type="tet",
    min_angle_degrees=30.0,
    max_cells=2_000_000,
)

# Plot the mesh
plot_mesh_3d(mesh_octree_tetrahedra, structural_model_result_octree, show_plotter=True)

# Export the mesh to Exodus
buf = export_mesh_results_to_exodus(mesh_octree_tetrahedra, type="imp")
with open("octree_tet.exo", "wb") as f:
    f.write(buf.getvalue())
buf.close()

#%% 5.2.3 Mixed mesh

mesh_octree_mixed = create_octree_mesh(
    geomodel_result=structural_model_result_octree,
    mesh_type="mix",
    min_angle_degrees=30.0,
    max_cells=2_000_000,
)


# Plot the mesh
plot_mesh_3d(mesh_octree_mixed, structural_model_result_octree, show_plotter=True)


# (Optional) The custom input expects basement (1-3), rock1 (4-6), rock2 (7-9).
octree_lithology_names = dict(enumerate_rock_units(structural_model_result_octree))
mixed_block_names = [octree_lithology_names[np.unique(ids).item()]
                     for ids in mesh_octree_mixed.cell_data["block_id"]]
# Export the mesh to Exodus
buf = export_mesh_results_to_exodus(
    mesh_octree_mixed,
    type="imp",
    group_by_lithology=True,
    lithology_names=octree_lithology_names,
)
with open("octree_mix.exo", "wb") as f:
    f.write(buf.getvalue())
buf.close()



#%% 5.2.4 Octree-informed structured mesh

# Choose the cell counts independently of the octree leaf count, within its
# finest resolution. A count of 0 selects half the finest resolution.
# The non-uniform spacing follows the octree's refinement density, but lithology
# is assigned at cell centres. Geological interfaces may therefore be less
# accurately represented than with the direct octree meshes above.
mesh_octree_informed = create_octree_mesh(
    geomodel_result=structural_model_result_octree,
    mesh_type="informed",
    n_cells_x=0,
    n_cells_y=0,
    n_cells_z=0,
    alpha=0.7,
    max_growth=1.3,
)

# Plot the mesh
plot_mesh_3d(mesh_octree_informed, structural_model_result_octree, show_plotter=True)

# Export the mesh to Exodus
buf = export_mesh_results_to_exodus(mesh_octree_informed, type="imp")
with open("octree_informed.exo", "wb") as f:
    f.write(buf.getvalue())
buf.close()


#%% 5.3 GOLEM hydrothermal simulations

#%% 5.3.1 Rock and fluid properties

# The same rock and fluid properties as in section 3.1.
octree_rock_properties = {
    "basement": RockUnitProperties(
        name="basement", porosity=0.10, permeability=1e-13,
        thermal_conductivity=50, density=3000, heat_capacity=1300,
    ),
    "rock1": RockUnitProperties(
        name="rock1", porosity=0.30, permeability=1e-11,
        thermal_conductivity=10, density=1000, heat_capacity=800,
    ),
    "rock2": RockUnitProperties(
        name="rock2", porosity=0.20, permeability=1e-12,
        thermal_conductivity=20, density=2000, heat_capacity=1700,
    ),
}
octree_fluid = FluidProperties(
    viscosity=1.0e-3,
    thermal_conductivity=15,
    density=2000,
    heat_capacity=1200,
)

octree_golem_workspace = os.path.join(golem_workspace, "octree_comparison")

#%% 5.3.2 GOLEM: custom hydrothermal problem (mixed mesh)

# Read the hand-written mixed mesh input with the GOLEM_MESH_FILE placeholder.
# Put the .i file in examples/synthetic_examples/model1, or set GOLEM_MIXED_INPUT_FILE.
mixed_golem_input_path = os.environ.get(
    "GOLEM_MIXED_INPUT_FILE",
    cwd + "/examples/synthetic_examples/model1/input_data/simulation_files/model1_mixed_octree_hydrothermal_SUPG.i",
)
with open(mixed_golem_input_path, encoding="utf-8") as f:
    custom_golem_input = f.read()

custom_golem_problem = GolemCustomBuilder(
    input_file_contents=custom_golem_input,
    input_file_path=mixed_golem_input_path,
    mesh_results=mesh_octree_mixed,
    geomodel_result=structural_model_result_octree,
    print_linear_residuals=False,
)

# Run the simulation
custom_golem_results = run_simulation_golem(
    problem=custom_golem_problem,
    image_name=golem_image,
    workspace_dir=os.path.join(octree_golem_workspace, "mix"),
    nproc=4,
    stream_output=True,
)

# Plot the simulation results
custom_golem_final_time = max(custom_golem_results.nodes_by_time.keys(), key=float)
plot_variable_at_a_time(custom_golem_results, "T", time=custom_golem_final_time, cmap="coolwarm", show_edges=True)
plot_variable_at_a_time(custom_golem_results, "p", time=custom_golem_final_time, cmap="coolwarm", show_edges=True)

#%% 5.3.3 GOLEM: generated hydrothermal problem (hex mesh)

golem_problem_octree_hex = GolemHydrothermalProblemBuilder(
    mesh_results=mesh_octree_hexahedra,
    geomodel_result=structural_model_result_octree,
    rock_properties=octree_rock_properties,
    fluid=octree_fluid,
    p_top=0.0,
    p_bottom=1.0e6,
    t_top=10.0,
    t_bottom=60.0,
    end_time=5e11,
    num_steps=3,
)

# Run the simulation
golem_results_octree_hex = run_simulation_golem(
    problem=golem_problem_octree_hex,
    image_name=golem_image,
    workspace_dir=os.path.join(octree_golem_workspace, "hex"),
    nproc=4,
    stream_output=True,
)

# Plot the simulation results
golem_final_time_octree_hex = max(golem_results_octree_hex.nodes_by_time.keys(), key=float)
plot_variable_at_a_time(golem_results_octree_hex, "T", time=golem_final_time_octree_hex, cmap="coolwarm", show_edges=True)
plot_variable_at_a_time(golem_results_octree_hex, "p", time=golem_final_time_octree_hex, cmap="coolwarm", show_edges=True)

#%% 5.3.4 GOLEM: generated hydrothermal problem (tet mesh)

golem_problem_octree_tet = GolemHydrothermalProblemBuilder(
    mesh_results=mesh_octree_tetrahedra,
    geomodel_result=structural_model_result_octree,
    rock_properties=octree_rock_properties,
    fluid=octree_fluid,
    p_top=0.0,
    p_bottom=1.0e6,
    t_top=10.0,
    t_bottom=60.0,
    end_time=5e11,
    num_steps=3,
)

# Run the simulation
golem_results_octree_tet = run_simulation_golem(
    problem=golem_problem_octree_tet,
    image_name=golem_image,
    workspace_dir=os.path.join(octree_golem_workspace, "tet"),
    nproc=4,
    stream_output=True,
)

# Plot the simulation results
golem_final_time_octree_tet = max(golem_results_octree_tet.nodes_by_time.keys(), key=float)
plot_variable_at_a_time(golem_results_octree_tet, "T", time=golem_final_time_octree_tet, cmap="coolwarm", show_edges=True)
plot_variable_at_a_time(golem_results_octree_tet, "p", time=golem_final_time_octree_tet, cmap="coolwarm", show_edges=True)

#%% 5.3.5 GOLEM: generated hydrothermal problem (octree-informed mesh)

# Use the same rock, fluid, boundary and time controls as the other generated
# octree simulations so the results can be compared on the same footing.
golem_problem_octree_informed = GolemHydrothermalProblemBuilder(
    mesh_results=mesh_octree_informed,
    geomodel_result=structural_model_result_octree,
    rock_properties=octree_rock_properties,
    fluid=octree_fluid,
    p_top=0.0,
    p_bottom=1.0e6,
    t_top=10.0,
    t_bottom=60.0,
    end_time=5e11,
    num_steps=3,
)

# Run the simulation
golem_results_octree_informed = run_simulation_golem(
    problem=golem_problem_octree_informed,
    image_name=golem_image,
    workspace_dir=os.path.join(octree_golem_workspace, "informed"),
    nproc=4,
    stream_output=True,
)

# Plot the simulation results
golem_final_time_octree_informed = max(golem_results_octree_informed.nodes_by_time.keys(), key=float)
plot_variable_at_a_time(golem_results_octree_informed, "T", time=golem_final_time_octree_informed, cmap="coolwarm", show_edges=True)
plot_variable_at_a_time(golem_results_octree_informed, "p", time=golem_final_time_octree_informed, cmap="coolwarm", show_edges=True)
