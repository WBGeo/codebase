[Mesh]
  [original_mesh]
    type = FileMeshGenerator
    file = ${GOLEM_MESH_FILE}
  []
  [rename_boundary]
    type = RenameBoundaryGenerator
    input = original_mesh
    # WBGeo writes the six faces in this order: left (x min), right (x max),
    # front (y min), back (y max), bottom (z min), top (z max); the same names
    # as the files/BC_<face>.csv of an earlier simulation.
    old_boundary = 'sideset_1 sideset_2 sideset_3 sideset_4 sideset_5 sideset_6'
    new_boundary = 'left right front back bottom top'
  []
[]

[GlobalParams]
  pore_pressure = pore_pressure
  temperature = temperature
  scaling_uo = scaling
  supg_uo = supg
[]

[Functions]
  # Source temperature
  [transient_heat_source]
    type = ParsedFunction
    expression = '2.0*(1-exp(-t/172800))*exp(-t/2592000)'
  []
  # Pressure boundary functions
  [pore_pressure_top_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 3'
    file_name = 'files/BC_top.csv'
    patch_size = 4
  []
  [pore_pressure_bottom_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 3'
    file_name = 'files/BC_bottom.csv'
    patch_size = 4
  []
  [pore_pressure_right_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 3'
    file_name = 'files/BC_right.csv'
    patch_size = 4
  []
  [pore_pressure_left_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 3'
    file_name = 'files/BC_left.csv'
    patch_size = 4
  []
  [pore_pressure_back_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 3'
    file_name = 'files/BC_back.csv'
    patch_size = 4
  []
  [pore_pressure_front_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 3'
    file_name = 'files/BC_front.csv'
    patch_size = 4
  []
  # Temperature boundary functions
  [temp_top_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 4'
    file_name = 'files/BC_top.csv'
    patch_size = 4
  []
  [temp_bottom_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 4'
    file_name = 'files/BC_bottom.csv'
    patch_size = 4
  []
  [temp_right_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 4'
    file_name = 'files/BC_right.csv'
    patch_size = 4
  []
  [temp_left_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 4'
    file_name = 'files/BC_left.csv'
    patch_size = 4
  []
  [temp_back_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 4'
    file_name = 'files/BC_back.csv'
    patch_size = 4
  []
  [temp_front_from_big]
    type = GolemFunctionInterpolateInSpace
    columns = '0 1 2 4'
    file_name = 'files/BC_front.csv'
    patch_size = 4
  []
[]

[Variables]
  [pore_pressure]
    [InitialCondition]
      type = GolemICFromFile
      dimension = 3
      file_name = 'files/IC_pressure.csv'
      patch_size = 4
    []
  []
  [temperature]
    [InitialCondition]
      type = GolemICFromFile
      dimension = 3
      file_name = 'files/IC_temperature.csv'
      patch_size = 4
    []
  []
[]

[Problem]
  type = FEProblem
  kernel_coverage_check = false
[]

[Kernels]
  # Volumetric source in temperature equation. No change to boundary CSVs.
  [transient_heat_input]
    type = BodyForce
    variable = temperature
    function = transient_heat_source
  []
  [darcy]
    type = GolemKernelH
    variable = pore_pressure
  []
  [fourier]
    type = GolemKernelT
    variable = temperature
  []
  [storageT]
    type = GolemKernelTimeTSUPG
    variable = temperature
  []
  [advective]
    type = GolemKernelTHSUPG
    variable = temperature
  []
[]

[Materials]
  [block_1]
    type = GolemMaterialTHSUPG
    block = 1
    porosity_initial = 0.1
    porosity_uo = porosity_1
    permeability_initial = 1e-12
    permeability_uo = permeability_1
    fluid_viscosity_initial = 0.001
    fluid_viscosity_uo = fluid_viscosity_1
    fluid_density_initial = 2000.0
    fluid_density_uo = fluid_density_1
    fluid_thermal_conductivity_uo = fluid_thermal_conductivity_1
    fluid_heat_capacity_uo = fluid_heat_capacity_1
    solid_thermal_conductivity_uo = solid_thermal_conductivity_1
    solid_heat_capacity_uo = solid_heat_capacity_1
    solid_density_uo = solid_density_1
  []
  [block_2]
    type = GolemMaterialTHSUPG
    block = 2
    porosity_initial = 0.3
    porosity_uo = porosity_2
    permeability_initial = 1e-10
    permeability_uo = permeability_2
    fluid_viscosity_initial = 0.001
    fluid_viscosity_uo = fluid_viscosity_2
    fluid_density_initial = 2000.0
    fluid_density_uo = fluid_density_2
    fluid_thermal_conductivity_uo = fluid_thermal_conductivity_2
    fluid_heat_capacity_uo = fluid_heat_capacity_2
    solid_thermal_conductivity_uo = solid_thermal_conductivity_2
    solid_heat_capacity_uo = solid_heat_capacity_2
    solid_density_uo = solid_density_2
  []
  [block_3]
    type = GolemMaterialTHSUPG
    block = 3
    porosity_initial = 0.2
    porosity_uo = porosity_3
    permeability_initial = 1e-11
    permeability_uo = permeability_3
    fluid_viscosity_initial = 0.001
    fluid_viscosity_uo = fluid_viscosity_3
    fluid_density_initial = 2000.0
    fluid_density_uo = fluid_density_3
    fluid_thermal_conductivity_uo = fluid_thermal_conductivity_3
    fluid_heat_capacity_uo = fluid_heat_capacity_3
    solid_thermal_conductivity_uo = solid_thermal_conductivity_3
    solid_heat_capacity_uo = solid_heat_capacity_3
    solid_density_uo = solid_density_3
  []
[]

[BCs]
  [pore_pressure_top_bc]
    type = FunctionDirichletBC
    function = pore_pressure_top_from_big
    variable = pore_pressure
    boundary = top
  []
  [temp_top_bc]
    type = FunctionDirichletBC
    function = temp_top_from_big
    variable = temperature
    boundary = top
  []
  [pore_pressure_bottom_bc]
    type = FunctionDirichletBC
    function = pore_pressure_bottom_from_big
    variable = pore_pressure
    boundary = bottom
  []
  [temp_bottom_bc]
    type = FunctionDirichletBC
    function = temp_bottom_from_big
    variable = temperature
    boundary = bottom
  []
  [pore_pressure_east_bc]
    type = FunctionDirichletBC
    function = pore_pressure_right_from_big
    variable = pore_pressure
    boundary = right
  []
  [temp_east_bc]
    type = FunctionDirichletBC
    function = temp_right_from_big
    variable = temperature
    boundary = right
  []
  [pore_pressure_west_bc]
    type = FunctionDirichletBC
    function = pore_pressure_left_from_big
    variable = pore_pressure
    boundary = left
  []
  [temp_west_bc]
    type = FunctionDirichletBC
    function = temp_left_from_big
    variable = temperature
    boundary = left
  []
  [pore_pressure_south_bc]
    type = FunctionDirichletBC
    function = pore_pressure_back_from_big
    variable = pore_pressure
    boundary = back
  []
  [temp_south_bc]
    type = FunctionDirichletBC
    function = temp_back_from_big
    variable = temperature
    boundary = back
  []
  [pore_pressure_north_bc]
    type = FunctionDirichletBC
    function = pore_pressure_front_from_big
    variable = pore_pressure
    boundary = front
  []
  [temp_north_bc]
    type = FunctionDirichletBC
    function = temp_front_from_big
    variable = temperature
    boundary = front
  []
[]

[UserObjects]
  [supg]
    type = GolemSUPG
    execute_on = 'INITIAL'
  []
  [scaling]
    type = GolemScaling
    execute_on = 'INITIAL'
  []
  [porosity_1]
    type = GolemPorosityConstant
    execute_on = 'INITIAL'
  []
  [permeability_1]
    type = GolemPermeabilityConstant
    execute_on = 'INITIAL'
  []
  [fluid_density_1]
    type = GolemFluidDensityConstant
    execute_on = 'INITIAL'
  []
  [fluid_viscosity_1]
    type = GolemFluidViscosityConstant
    execute_on = 'INITIAL'
  []
  [fluid_thermal_conductivity_1]
    type = GolemFluidThermalConductivityConstant
    value = 75.0
    execute_on = 'INITIAL'
  []
  [fluid_heat_capacity_1]
    type = GolemFluidHeatCapacityConstant
    value = 1200.0
    execute_on = 'INITIAL'
  []
  [solid_thermal_conductivity_1]
    type = GolemSolidThermalConductivityConstant
    value = 250.0
    execute_on = 'INITIAL'
  []
  [solid_heat_capacity_1]
    type = GolemSolidHeatCapacityConstant
    value = 1300.0
    execute_on = 'INITIAL'
  []
  [solid_density_1]
    type = GolemSolidDensityConstant
    value = 3000.0
    execute_on = 'INITIAL'
  []
  [porosity_2]
    type = GolemPorosityConstant
    execute_on = 'INITIAL'
  []
  [permeability_2]
    type = GolemPermeabilityConstant
    execute_on = 'INITIAL'
  []
  [fluid_density_2]
    type = GolemFluidDensityConstant
    execute_on = 'INITIAL'
  []
  [fluid_viscosity_2]
    type = GolemFluidViscosityConstant
    execute_on = 'INITIAL'
  []
  [fluid_thermal_conductivity_2]
    type = GolemFluidThermalConductivityConstant
    value = 75.0
    execute_on = 'INITIAL'
  []
  [fluid_heat_capacity_2]
    type = GolemFluidHeatCapacityConstant
    value = 1200.0
    execute_on = 'INITIAL'
  []
  [solid_thermal_conductivity_2]
    type = GolemSolidThermalConductivityConstant
    value = 50.0
    execute_on = 'INITIAL'
  []
  [solid_heat_capacity_2]
    type = GolemSolidHeatCapacityConstant
    value = 800.0
    execute_on = 'INITIAL'
  []
  [solid_density_2]
    type = GolemSolidDensityConstant
    value = 1000.0
    execute_on = 'INITIAL'
  []
  [porosity_3]
    type = GolemPorosityConstant
    execute_on = 'INITIAL'
  []
  [permeability_3]
    type = GolemPermeabilityConstant
    execute_on = 'INITIAL'
  []
  [fluid_density_3]
    type = GolemFluidDensityConstant
    execute_on = 'INITIAL'
  []
  [fluid_viscosity_3]
    type = GolemFluidViscosityConstant
    execute_on = 'INITIAL'
  []
  [fluid_thermal_conductivity_3]
    type = GolemFluidThermalConductivityConstant
    value = 75.0
    execute_on = 'INITIAL'
  []
  [fluid_heat_capacity_3]
    type = GolemFluidHeatCapacityConstant
    value = 1200.0
    execute_on = 'INITIAL'
  []
  [solid_thermal_conductivity_3]
    type = GolemSolidThermalConductivityConstant
    value = 100.0
    execute_on = 'INITIAL'
  []
  [solid_heat_capacity_3]
    type = GolemSolidHeatCapacityConstant
    value = 1700.0
    execute_on = 'INITIAL'
  []
  [solid_density_3]
    type = GolemSolidDensityConstant
    value = 2000.0
    execute_on = 'INITIAL'
  []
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
      petsc_options_iname = '-ksp_type -ksp_rtol -ksp_max_it -snes_type -snes_linesearch_type -snes_atol -snes_stol -snes_max_it'
      petsc_options_value = 'fgmres 1.0e-12 50 newtonls basic 1.0e-04 0 100'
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
  solve_type = NEWTON
  start_time = 0
  end_time = 216000
  dt = 21600
  nl_abs_tol = 1e-4
  nl_rel_tol = 1e-08
  nl_max_its = 100
[]

[Outputs]
  print_linear_residuals = false
  [out]
    type = Exodus
    execute_on = 'INITIAL TIMESTEP_END'
  []
  # [csv]
  #   type = CSV
  # []
[]
