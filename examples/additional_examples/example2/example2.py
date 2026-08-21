# %%
# Importing necessary libraries
import os
import sys
from pathlib import Path

import pandas as pd

from core.structural_modeling_components.structural_objects.grids.grid_classes import RegularGrid

from core.object_components import InputData_StructuralElements, InputData_FaultElements
from core.structural_modeling_components import general, general_faults
from core.structural_modeling_components.structural_modeling_visualization.structural_modeling_visualization import (
plot_structural_model_2D, plot_structural_model_3D, plot_fault_model_3D, plot_fault_model_2D,
plot_fault_input_data_3D, plot_input_data_3D)
from core.meshing_components.explicit.structured.mesh_data import create_structured_mesh_data
from core.meshing_components.explicit.unstructured.mesh_data import create_unstructured_mesh_data, \
  load_wells_from_csv, load_shafts_from_csv, load_sources_from_csv, load_planes_from_csv, load_ellipses_from_csv, load_triangulations_planes_from_csv
from core.meshing_components.meshing_visualization.meshing_visualization import plot_mesh_3d
from core.meshing_components.implicit.export_implicit import create_implicit_structured_mesh
from core.meshing_components.mesh_format.mesh_export import (
    export_mesh_results_to_exodus, export_mesh_results_to_vtu,
    export_mesh_results_to_vtk, export_mesh_results_to_feflow,
    export_mesh_results_to_gmsh, export_mesh_results_to_stl,
    export_mesh_results_to_vtm, export_mesh_results_to_ansys,
    export_mesh_results_to_abaqus)

# %%
def find_project_root(start: Path = None) -> Path:
    """Walk upward from start (default: cwd) until a folder containing both
    'core' and 'examples' is found. PyCharm, VS Code, and JupyterLab start
    notebook kernels with different working directories, so os.getcwd() alone
    is not a reliable anchor for the project root."""
    path = Path(start or os.getcwd()).resolve()
    for candidate in [path, *path.parents]:
        if (candidate / "core").is_dir() and (candidate / "examples").is_dir():
            return candidate
    raise RuntimeError("Could not locate project root (expected 'core' and 'examples' folders)")

cwd = str(find_project_root())
cwd
# WORKFLOW Synthetic Model 2: 1 fault, 1 unconformity, 2 stratigraphic groups

# %%

# Create a grid for the model
grid = RegularGrid(
    extent=(0, 2500, 0, 500, 0, 1000),  # Example grid extent
    resolution=(125, 25, 50)  # Example resolution
)

# %%

# Create input data for the fault elements
data_faults = InputData_FaultElements(name='Faults_Model_2',
                                      fault_surface_points=pd.read_csv(
                                          cwd + "/input_data/example3_surface_points_df.csv"),
                                      fault_orientations=pd.read_csv(
                                          cwd + "/input_data/example3_orientations_df.csv"),
                                      fault_names=['fault1', 'fault2'])

# %%

# Plot fault input data without model context
plot_fault_input_data_3D(data_faults)

# %%

# Create FaultFrame
fault_frame = general_faults.build_fault_frame(
    input_data_fault_elements=data_faults,
    grid=grid
)

fault_frame.detailed_report()

# %%

# Plot the fault input input_data (2D and 3D possible)
plot_fault_model_2D(fault_frame)
plot_fault_model_3D(fault_frame)

# %%

# Compute fault model result
fault_model_result = general_faults.compute_fault_domains(fault_frame)

# %%

# Plot the fault model results (2D and 3D possible)
plot_fault_model_2D(fault_model_result.fault_frame)
plot_fault_model_3D(fault_model_result.fault_frame)


# %%

# Create input data for the structural elements
data_elements = InputData_StructuralElements(name='Example_2',
                                             mapping_object={
                                                 "Strat_Series1": ('rock2','rock1')},
                                             surface_points=pd.read_csv(
                                                 cwd + "/input_data/example3_surface_points_df.csv"),
                                             orientations=pd.read_csv(
                                                 cwd + "/input_data/example3_orientations_df.csv")
                                             )

# %%

# Plot input data without model context
plot_input_data_3D(data_elements)

# %%

# Create a StructuralFrame and include the fault frame
frame = general.build_structural_frame(input_data_elements=data_elements,
                                       grid=grid,
                                       fault_model_results=fault_model_result
                                       )

frame.detailed_report()

# %%

# Plot the input data (2D and 3D possible)
plot_structural_model_2D(frame)
plot_structural_model_3D(frame)

# %%

# Set interpolation methods for each stratigraphic series

# Set another interpolation method per group
# frame["Strat_Series1"].set_interpolation_method("Ordinary Kriging")
# frame["Strat_Series2"].set_interpolation_method("Universal Co-Kriging")

# Configure interpolation parameters if needed (available parameters depend on the interpolation method)
# frame["Strat_Series1"].configure_interpolation_params()
# frame["Strat_Series2"].configure_interpolation_params()

# frame.detailed_report()


# %%

# Compute structural model result
structural_model_result = general.compute_structural_model(
    frame,
    extract_meshes=True,
    verbose=True,
)

# %%

# Plot the results (2D and 3D possible)
plot_structural_model_2D(structural_model_result.structural_frame)
plot_structural_model_3D(structural_model_result.structural_frame, show_surface_meshes=True)
