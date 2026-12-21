# Model 1: mixed octree hydrothermal simulation (GOLEM/MOOSE).
# SUPG thermal stabilization trial using the supplied builder's stabilized formulation.
# Diagnostic run: 100 nominal time steps at 5e9 s; identical physical parameters.
# Comparison note: isolate stabilization and time-step effects in separate runs.
# Mesh: use the REORDERED simulation Exodus mesh (not an unchecked raw export).
# GolemCustomBuilder stages the ordered mesh and resolves the mesh placeholder.
# Required physical blocks: basement 1-3, rock1 4-6, rock2 7-9.
# Required node sets: bottom and top; assumed z extent: 0 to 1000 m.
# If actual node z bounds differ, update the initial-pressure and temperature
# functions accordingly. No fault blocks are assumed.
[Mesh]
  [input_mesh]
    type = FileMeshGenerator
    file = ${GOLEM_MESH_FILE}
  []
  [create_sideset]
    type = SideSetsFromNodeSetsGenerator
    input = input_mesh
  []
[]

[GlobalParams]
  pore_pressure = pore_pressure
  temperature = temperature
  scaling_uo = scaling
  supg_uo = supg

[]

[Variables]
  [./pore_pressure]
    order = FIRST
    family = LAGRANGE
    [InitialCondition]
      type = FunctionIC
      function = initial_pressure
    []
  [../]
  [./temperature]
    order = FIRST
    family = LAGRANGE
    [InitialCondition]
      type = FunctionIC
      function = initial_temperature
    []
  [../]
[]

[Kernels]
  [./HKernel]
    type = GolemKernelH
    variable = pore_pressure
  [../]
  [./temp_time]
    type = GolemKernelTimeTSUPG
    variable = temperature
  [../]
  [./TKernel]
    type = GolemKernelT
    variable = temperature
  [../]
  [./THKernel]
    type = GolemKernelTHSUPG
    variable = temperature
  [../]
[]

[AuxVariables]
  [./vx]
    order = CONSTANT
    family = MONOMIAL
  [../]
  [./vy]
    order = CONSTANT
    family = MONOMIAL
  [../]
  [./vz]
    order = CONSTANT
    family = MONOMIAL
  [../]
[]

[AuxKernels]
  [./darcyx]
    type = GolemDarcyVelocity
    variable = vx
    component = 0
  [../]
  [./darcyy]
    type = GolemDarcyVelocity
    variable = vy
    component = 1
  [../]
  [./darcyz]
    type = GolemDarcyVelocity
    variable = vz
    component = 2
  [../]
[]


[Functions]
  [initial_pressure]
    type = ParsedFunction
    expression = 'gradient*(z-z_bottom)+pressure_bottom'
    symbol_names = 'gradient z_bottom pressure_bottom'
    symbol_values = '-1000.0 0.0 1000000.0'
  []
  [initial_temperature]
    type = ParsedFunction
    expression = 'gradient*(z-z_bottom)+temperature_bottom'
    symbol_names = 'gradient z_bottom temperature_bottom'
    symbol_values = '-0.05 0.0 60.0'
  []
[]


[BCs]
  [pressure_bottom]
    type = DirichletBC
    variable = pore_pressure
    boundary = bottom
    value = 1000000.0
  []
  [pressure_top]
    type = DirichletBC
    variable = pore_pressure
    boundary = top
    value = 0.0
  []
  [temperature_bottom]
    type = DirichletBC
    variable = temperature
    boundary = bottom
    value = 60.0
  []
  [temperature_top]
    type = DirichletBC
    variable = temperature
    boundary = top
    value = 10.0
  []
[]

[Materials]
  # basement
  [./material_1]
    type = GolemMaterialTHSUPG
    block = '1 2 3'
    porosity_initial = 0.1
    porosity_uo = porosity_1
    permeability_initial = 1e-13
    permeability_uo = permeability_1
    fluid_viscosity_initial = 0.001
    fluid_viscosity_uo = fluid_viscosity_1
    fluid_density_initial = 2000
    fluid_density_uo = fluid_density_1
    fluid_thermal_conductivity_uo = fluid_thermal_conductivity_1
    fluid_heat_capacity_uo = fluid_heat_capacity_1
    solid_thermal_conductivity_uo = solid_thermal_conductivity_1
    solid_heat_capacity_uo = solid_heat_capacity_1
    solid_density_uo = solid_density_1
  [../]
  # rock1
  [./material_2]
    type = GolemMaterialTHSUPG
    block = '4 5 6'
    porosity_initial = 0.3
    porosity_uo = porosity_4
    permeability_initial = 1e-11
    permeability_uo = permeability_4
    fluid_viscosity_initial = 0.001
    fluid_viscosity_uo = fluid_viscosity_4
    fluid_density_initial = 2000
    fluid_density_uo = fluid_density_4
    fluid_thermal_conductivity_uo = fluid_thermal_conductivity_4
    fluid_heat_capacity_uo = fluid_heat_capacity_4
    solid_thermal_conductivity_uo = solid_thermal_conductivity_4
    solid_heat_capacity_uo = solid_heat_capacity_4
    solid_density_uo = solid_density_4
  [../]
  # rock2
  [./material_3]
    type = GolemMaterialTHSUPG
    block = '7 8 9'
    porosity_initial = 0.2
    porosity_uo = porosity_7
    permeability_initial = 1e-12
    permeability_uo = permeability_7
    fluid_viscosity_initial = 0.001
    fluid_viscosity_uo = fluid_viscosity_7
    fluid_density_initial = 2000
    fluid_density_uo = fluid_density_7
    fluid_thermal_conductivity_uo = fluid_thermal_conductivity_7
    fluid_heat_capacity_uo = fluid_heat_capacity_7
    solid_thermal_conductivity_uo = solid_thermal_conductivity_7
    solid_heat_capacity_uo = solid_heat_capacity_7
    solid_density_uo = solid_density_7
  [../]
[]

[UserObjects]
  [./scaling]
    type = GolemScaling
    execute_on = 'INITIAL'
  [../]
  [./supg]
    type = GolemSUPG
    execute_on = 'INITIAL'
  [../]
  [./porosity_1]
    type = GolemPorosityConstant
    execute_on = 'INITIAL'
  [../]
  [./permeability_1]
    type = GolemPermeabilityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_density_1]
    type = GolemFluidDensityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_viscosity_1]
    type = GolemFluidViscosityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_thermal_conductivity_1]
    type = GolemFluidThermalConductivityConstant
    value = 15
    execute_on = 'INITIAL'
  [../]
  [./fluid_heat_capacity_1]
    type = GolemFluidHeatCapacityConstant
    value = 1200
    execute_on = 'INITIAL'
  [../]
  [./solid_thermal_conductivity_1]
    type = GolemSolidThermalConductivityConstant
    value = 50
    execute_on = 'INITIAL'
  [../]
  [./solid_heat_capacity_1]
    type = GolemSolidHeatCapacityConstant
    value = 1300
    execute_on = 'INITIAL'
  [../]
  [./solid_density_1]
    type = GolemSolidDensityConstant
    value = 3000
    execute_on = 'INITIAL'
  [../]
  [./porosity_4]
    type = GolemPorosityConstant
    execute_on = 'INITIAL'
  [../]
  [./permeability_4]
    type = GolemPermeabilityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_density_4]
    type = GolemFluidDensityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_viscosity_4]
    type = GolemFluidViscosityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_thermal_conductivity_4]
    type = GolemFluidThermalConductivityConstant
    value = 15
    execute_on = 'INITIAL'
  [../]
  [./fluid_heat_capacity_4]
    type = GolemFluidHeatCapacityConstant
    value = 1200
    execute_on = 'INITIAL'
  [../]
  [./solid_thermal_conductivity_4]
    type = GolemSolidThermalConductivityConstant
    value = 10
    execute_on = 'INITIAL'
  [../]
  [./solid_heat_capacity_4]
    type = GolemSolidHeatCapacityConstant
    value = 800
    execute_on = 'INITIAL'
  [../]
  [./solid_density_4]
    type = GolemSolidDensityConstant
    value = 1000
    execute_on = 'INITIAL'
  [../]
  [./porosity_7]
    type = GolemPorosityConstant
    execute_on = 'INITIAL'
  [../]
  [./permeability_7]
    type = GolemPermeabilityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_density_7]
    type = GolemFluidDensityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_viscosity_7]
    type = GolemFluidViscosityConstant
    execute_on = 'INITIAL'
  [../]
  [./fluid_thermal_conductivity_7]
    type = GolemFluidThermalConductivityConstant
    value = 15
    execute_on = 'INITIAL'
  [../]
  [./fluid_heat_capacity_7]
    type = GolemFluidHeatCapacityConstant
    value = 1200
    execute_on = 'INITIAL'
  [../]
  [./solid_thermal_conductivity_7]
    type = GolemSolidThermalConductivityConstant
    value = 20
    execute_on = 'INITIAL'
  [../]
  [./solid_heat_capacity_7]
    type = GolemSolidHeatCapacityConstant
    value = 1700
    execute_on = 'INITIAL'
  [../]
  [./solid_density_7]
    type = GolemSolidDensityConstant
    value = 2000
    execute_on = 'INITIAL'
  [../]
[]

[Preconditioning]
  active = 'fieldsplit'
  [./fieldsplit]
    type = FSP
    topsplit = pT
    [./pT]
      splitting = 'p T'
      splitting_type = multiplicative
      petsc_options = '-snes_ksp_ew'
      petsc_options_iname = '-ksp_type -ksp_rtol -ksp_max_it -snes_type -snes_linesearch_type'
      petsc_options_value = 'fgmres 1.0e-12 50 newtonls basic'
    [../]
    [./p]
      vars = 'pore_pressure'
      petsc_options_iname = '-ksp_type -pc_type -pc_hypre_type'
      petsc_options_value = 'preonly hypre boomeramg'
    [../]
    [./T]
      vars = 'temperature'
      petsc_options_iname = '-ksp_type -pc_type -sub_pc_type -sub_pc_factor_levels -ksp_rtol -ksp_max_it'
      petsc_options_value = 'fgmres asm ilu 1 1.0e-04 500'
    [../]
  [../]
[]

[Executioner]
  type = Transient
  solve_type = Newton
  automatic_scaling = true
  start_time = 0.0
  end_time = 500000000000.0
  #dt = 5e9
  dt=1.6667e11
  dtmin = 5e6
  num_steps = 100
  nl_abs_tol = 1.0e-04
  nl_rel_step_tol = 0
  nl_max_its = 100
[]

[Outputs]
  time_step_interval = 1
  print_linear_residuals = false
  perf_graph = true
  [exo]
    type = Exodus
    file_base = 'output/wbgeo'
    execute_on = 'INITIAL TIMESTEP_END'
  []
  [csv]
    type = CSV
  []
[]
