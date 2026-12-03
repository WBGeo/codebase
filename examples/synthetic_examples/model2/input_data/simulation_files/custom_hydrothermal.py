"""
Custom SfePy input file for model 2 (fault with a damage zone, unstructured
mesh, flow and heat): a two-stage solve (steady Darcy pressure -> Darcy
velocity -> transient heat with advection) for SfepyCustomBuilder, written
without anything SfepyHydrothermalProblemBuilder generates.

WHAT THIS FILE DEMONSTRATES
---------------------------
SfepyHydrothermalProblemBuilder generates its pressure and heat input files
itself. This file shows the complementary case: the same kind of problem
written by hand. It uses only
  - the mesh groups ('cells of group N'): one group per volume block of the
    mesh, see `regions` below;
  - SfePy's coordinate-based boundary selectors ('vertices in (z < ...)');
  - the segregated pressure/heat physics with dw_advect_div_free advection,
    as SfepyHydrothermalProblemBuilder implements it (see its docstring).

The fault acts through its damage zone, a rock unit of its own
(fault_damage_zone) set in the structural model; SfePy has no fault elements.

`regions`, `materials` and `equations` are written out literally, so that
WBGeo can read the material values per group (plot_builder_materials, the
material preview) without running the file.

WHAT THIS FILE IS TIED TO
-------------------------
Like every custom SfePy file, this file is mesh-specific: the group numbers
are the volume blocks of the mesh of WBGeo1.0_model2.py (fault damage zone of
60 m; unstructured mesh with tolerance=50, mesh_size=50, curve_mesh_size=5).
Another mesh can number its blocks differently (the block order follows the
meshed volumes). Look the numbers up for your mesh with

    from core.simulation_components.simulation_packages.sfepy.sfepy_model_builder import (
        enumerate_rock_units, map_mat_id_to_lithology)
    names = dict(enumerate_rock_units(structural_model_result))
    print({g: names[lith] for g, lith in map_mat_id_to_lithology(mesh_explicit_unstructured).items()})

The rock and fluid properties are those of WBGeo1.0_model2.py (section 3.1).
Boundary conditions: p_top=0, p_bottom=1e6 Pa, t_top=10, t_bottom=60 degC;
t0=0, t1=5e11 s in three time steps.

HOW MULTI-STAGE WORKS IN A SINGLE FILE
--------------------------------------
sfepy-run imports this file as a Python module before it reads the
module-level regions/materials/equations it will solve. STAGE 1 below solves
the steady Darcy pressure in-process with SfePy's library API (its own conf in
a temporary file) and keeps the per-cell Darcy velocity in memory. STAGE 2
(the module-level names) is the transient heat problem sfepy-run solves; it
reads the velocity through one material function per group.

Run it with:
    custom_builder = SfepyCustomBuilder(input_file_contents=open("custom_hydrothermal.py").read(),
                                        mesh_results=mesh_explicit_unstructured,
                                        geomodel_result=structural_model_result)
    result = run_simulation_sfepy(custom_builder)
"""
import os
import tempfile

import numpy as np
import pyvista as pv

filename_mesh = os.environ.get("TEMP_MESH_FILE", "filename.mesh")
_output_dir = os.environ.get("SFEpy_OUTPUT_DIR", "output")
os.makedirs(_output_dir, exist_ok=True)

# =======================================================================
# Model input: fluid, boundary conditions, time, mesh groups and rocks
# =======================================================================
VISCOSITY = 1.0e-3          # Pa s
K_FLUID = 0.6               # W/m/K
RHO_C_FLUID = 4.186e6       # J/m3/K
P_TOP = 0.0                 # Pa
P_BOTTOM = 1.0e6
T_TOP = 10.0                # degC
T_BOTTOM = 60.0
Z_BOTTOM = 0.0              # m, model extent in z
Z_TOP = 1000.0
T0 = 0.0                    # s
T1 = 5.0e11
N_STEPS = 3

regions = {
    'Omega': 'all',
    'Omega0': 'cells of group 0',  # basement
    'Omega1': 'cells of group 1',  # fault_damage_zone
    'Omega2': 'cells of group 2',  # rock1
    'Omega3': 'cells of group 3',  # rock2
    'Omega4': 'cells of group 4',  # rock3
    'Omega5': 'cells of group 5',  # rock4
    'Gamma_Bottom': ('vertices in (z < 0.001)', 'facet'),
    'Gamma_Top': ('vertices in (z > 999.999)', 'facet'),
}
GROUPS = [int(selector.split()[-1]) for selector in regions.values()
          if isinstance(selector, str) and selector.startswith('cells of group')]

# Per group: bulk thermal conductivity and heat capacity (arithmetic means of solid and fluid,
# porosity-weighted). Every energy term is divided by rho_f*c_f: better conditioning, same
# solution; the advection coefficient is then the Darcy velocity itself. Porosity, permeability
# and viscosity are read by stage 1 and shown by the material preview.
materials = {
    'therm0': ({  # basement
        'k_eff': ((1 - 0.05) * 3.0 + 0.05 * K_FLUID) / RHO_C_FLUID,
        'rho_c_eff': ((1 - 0.05) * 2.2e6 + 0.05 * RHO_C_FLUID) / RHO_C_FLUID,
        'porosity': 0.05,
        'permeability': 1e-15,
        'viscosity': VISCOSITY,
    },),
    'darcy0': 'velocity_fn_0',
    'therm1': ({  # fault_damage_zone: low porosity and permeability (a sealing fault)
        'k_eff': ((1 - 0.02) * 0.5 + 0.02 * K_FLUID) / RHO_C_FLUID,
        'rho_c_eff': ((1 - 0.02) * 2.3e6 + 0.02 * RHO_C_FLUID) / RHO_C_FLUID,
        'porosity': 0.02,
        'permeability': 1e-19,
        'viscosity': VISCOSITY,
    },),
    'darcy1': 'velocity_fn_1',
    'therm2': ({  # rock1
        'k_eff': ((1 - 0.15) * 2.5 + 0.15 * K_FLUID) / RHO_C_FLUID,
        'rho_c_eff': ((1 - 0.15) * 2.2e6 + 0.15 * RHO_C_FLUID) / RHO_C_FLUID,
        'porosity': 0.15,
        'permeability': 1e-14,
        'viscosity': VISCOSITY,
    },),
    'darcy2': 'velocity_fn_2',
    'therm3': ({  # rock2
        'k_eff': ((1 - 0.15) * 2.5 + 0.15 * K_FLUID) / RHO_C_FLUID,
        'rho_c_eff': ((1 - 0.15) * 2.2e6 + 0.15 * RHO_C_FLUID) / RHO_C_FLUID,
        'porosity': 0.15,
        'permeability': 1e-14,
        'viscosity': VISCOSITY,
    },),
    'darcy3': 'velocity_fn_3',
    'therm4': ({  # rock3
        'k_eff': ((1 - 0.15) * 2.0 + 0.15 * K_FLUID) / RHO_C_FLUID,
        'rho_c_eff': ((1 - 0.15) * 2.1e6 + 0.15 * RHO_C_FLUID) / RHO_C_FLUID,
        'porosity': 0.15,
        'permeability': 1e-14,
        'viscosity': VISCOSITY,
    },),
    'darcy4': 'velocity_fn_4',
    'therm5': ({  # rock4
        'k_eff': ((1 - 0.15) * 2.0 + 0.15 * K_FLUID) / RHO_C_FLUID,
        'rho_c_eff': ((1 - 0.15) * 2.1e6 + 0.15 * RHO_C_FLUID) / RHO_C_FLUID,
        'porosity': 0.15,
        'permeability': 1e-14,
        'viscosity': VISCOSITY,
    },),
    'darcy5': 'velocity_fn_5',
}


# PETSc if petsc4py is installed (AMG copes with the permeability contrast of the
# damage zone), otherwise a direct solver (fine for this mesh size).
try:
    import petsc4py  # noqa: F401
    _HAS_PETSC = True
except ImportError:
    _HAS_PETSC = False


def _linear_solver(precond):
    if not _HAS_PETSC:
        return ('ls.scipy_direct', {})
    options = {'method': 'fgmres', 'precond': precond, 'ksp_gmres_restart': 100, 'ksp_divtol': 1.0e12,
               'i_max': 500, 'eps_a': 1.0e-12, 'eps_r': 1e-8, 'verbose': 2}
    if precond == 'asm':
        options.update({'sub_precond': 'ilu', 'pc_asm_overlap': 2, 'sub_pc_factor_levels': 3})
    return ('ls.petsc', options)


# =======================================================================
# STAGE 1 (runs when sfepy-run imports this file): steady Darcy pressure,
# solved in-process with its own conf; keeps the per-cell Darcy velocity.
# =======================================================================
_k_over_mu = {g: materials[f'therm{g}'][0]['permeability'] / VISCOSITY for g in GROUPS}
_stage1_materials = {f'm{g}': ({'k_over_mu': (np.eye(3) * k).tolist()},) for g, k in _k_over_mu.items()}
_stage1_equation = "\n  + ".join(f"dw_diffusion.i.Omega{g}(m{g}.k_over_mu, q, p)" for g in GROUPS) + "\n  = 0"
_stage1_output_dir = tempfile.mkdtemp(prefix="stage1_pressure_")
_stage1_conf_text = f"""
import os
filename_mesh = os.environ.get('TEMP_MESH_FILE', 'filename.mesh')
regions = {regions!r}
fields = {{'pressure': ('real', 1, 'Omega', 1)}}
variables = {{'p': ('unknown field', 'pressure', 1), 'q': ('test field', 'pressure', 'p')}}
materials = {_stage1_materials!r}
ebcs = {{'p_bottom': ('Gamma_Bottom', {{'p.0': {P_BOTTOM!r}}}), 'p_top': ('Gamma_Top', {{'p.0': {P_TOP!r}}})}}
integrals = {{'i': 1}}
equations = {{'flow': '''{_stage1_equation}'''}}
solvers = {{
    'ls': {_linear_solver('gamg')!r},
    'newton': ('nls.newton', {{'i_max': 1, 'eps_a': 1e-6, 'eps_r': 1e-8, 'is_linear': True}}),
}}
options = {{'nls': 'newton', 'ls': 'ls', 'output_dir': {_stage1_output_dir!r}}}
"""
_stage1_conf_path = os.path.join(_stage1_output_dir, "stage1_pressure.py")
with open(_stage1_conf_path, "w") as _f:
    _f.write(_stage1_conf_text)

from sfepy.base.conf import ProblemConf
from sfepy.discrete import Problem

_stage1_problem = Problem.from_conf(ProblemConf.from_file(_stage1_conf_path), init_equations=True)
_stage1_problem.time_update()
_stage1_state = _stage1_problem.solve()
_stage1_vtk_path = os.path.join(_stage1_output_dir, "pressure.vtk")
_stage1_problem.save_state(_stage1_vtk_path, state=_stage1_state)

# Darcy velocity v = -(k/mu) grad(p), with grad(p) from the nodal P1 pressure of each tetrahedron
# (differentiating cell-averaged pressure would create artificial jumps at material interfaces).
_grid = pv.read(_stage1_vtk_path)
_pressure = np.asarray(_grid.point_data["p"], dtype=float).reshape(-1)
_cells = _grid.cells_dict.get(pv.CellType.TETRA)
if _cells is None or len(_cells) != _grid.n_cells:
    raise ValueError("custom_hydrothermal.py expects a tetrahedral volume mesh")
_xyz = np.asarray(_grid.points, dtype=float)[_cells]
_dx = _xyz - _xyz.mean(axis=1, keepdims=True)
_dp = _pressure[_cells] - _pressure[_cells].mean(axis=1, keepdims=True)
_grad_p = np.linalg.solve(np.einsum("nki,nkj->nij", _dx, _dx), np.einsum("nki,nk->ni", _dx, _dp))

# Split by SfePy's own region cell ids (cells of the groups can be interleaved).
_stage1_velocity = {
    g: -_k_over_mu[g] * _grad_p[_stage1_problem.domain.regions[f'Omega{g}'].get_cells()]
    for g in GROUPS
}

# =======================================================================
# STAGE 2 (the conf sfepy-run solves): transient heat with advection
# =======================================================================
fields = {
    'temperature': ('real', 1, 'Omega', 1),
}

t0 = T0
t1 = T1
num_steps = N_STEPS + 1  # SfePy's n_step counts the time points, including t0
dt = (t1 - t0) / N_STEPS

variables = {
    'T': ('unknown field', 'temperature', 0, 1),
    's': ('test field', 'temperature', 'T'),
}


def _velocity_function(group):
    def velocity(ts, coors, mode=None, problem=None, **kwargs):
        if mode != 'qp':
            return
        v_cells = _stage1_velocity[group]  # (n_cells_in_region, 3), from stage 1
        v = np.repeat(v_cells, coors.shape[0] // v_cells.shape[0], axis=0)
        return {'v': v.reshape(v.shape[0], v.shape[1], 1)}
    return velocity


def ic_temp(coor, ic=None):
    return T_TOP + (T_BOTTOM - T_TOP) * (Z_TOP - coor[:, 2]) / (Z_TOP - Z_BOTTOM)


functions = {'ic_temp': (ic_temp,), **{f'velocity_fn_{g}': (_velocity_function(g),) for g in GROUPS}}

ics = {
    'ic': ('Omega', {'T.0': 'ic_temp'}),
}

ebcs = {
    'T_bottom': ('Gamma_Bottom', {'T.0': T_BOTTOM}),
    'T_top': ('Gamma_Top', {'T.0': T_TOP}),
}

integrals = {
    'i': 2,
}

equations = {
    'heat': """dw_volume_dot.i.Omega0(therm0.rho_c_eff, s, dT/dt)
  + dw_laplace.i.Omega0(therm0.k_eff, s, T)
  + dw_advect_div_free.i.Omega0(darcy0.v, s, T)
  + dw_volume_dot.i.Omega1(therm1.rho_c_eff, s, dT/dt)
  + dw_laplace.i.Omega1(therm1.k_eff, s, T)
  + dw_advect_div_free.i.Omega1(darcy1.v, s, T)
  + dw_volume_dot.i.Omega2(therm2.rho_c_eff, s, dT/dt)
  + dw_laplace.i.Omega2(therm2.k_eff, s, T)
  + dw_advect_div_free.i.Omega2(darcy2.v, s, T)
  + dw_volume_dot.i.Omega3(therm3.rho_c_eff, s, dT/dt)
  + dw_laplace.i.Omega3(therm3.k_eff, s, T)
  + dw_advect_div_free.i.Omega3(darcy3.v, s, T)
  + dw_volume_dot.i.Omega4(therm4.rho_c_eff, s, dT/dt)
  + dw_laplace.i.Omega4(therm4.k_eff, s, T)
  + dw_advect_div_free.i.Omega4(darcy4.v, s, T)
  + dw_volume_dot.i.Omega5(therm5.rho_c_eff, s, dT/dt)
  + dw_laplace.i.Omega5(therm5.k_eff, s, T)
  + dw_advect_div_free.i.Omega5(darcy5.v, s, T)
  = 0""",
}

solvers = {
    'ls': _linear_solver('asm'),
    'newton': ('nls.newton', {
        'i_max': 1,
        'eps_a': 1e-6,
        'is_linear': True,
        'report_status': True,
    }),
    'ts': ('ts.simple', {
        't0': t0,
        't1': t1,
        'n_step': num_steps,
        'verbose': 1,
    }),
}

options = {
    'nls': 'newton',
    'ls': 'ls',
    'ts': 'ts',
    'save_times': 'all',
    'output_dir': _output_dir,
}
