# Uncertainty analysis in WBGeo: design plan

Update 2026-12-17: the UI side (Alex) sent a worked design of composite components and loops,
already running in WBGeo; how it maps onto this plan and what is still missing: 3a.

Status (2026-12-15): stages 0, 1, 1b done; stage 2 partly done (spreads and correlation, the
Structural Model Ensemble type with plots, report, surfaces and access methods: backend only,
pushed on `jvh_dev_uncertainty` up to 007c14f). Next: stage 4 (Workbench registration) or the open
parts of stage 2. First version of this plan: 2026-12-11. It builds on the research report
[`reports/Uncertainty analysis for WBGeo.md`](reports/Uncertainty%20analysis%20for%20WBGeo.md)
and on a sketch from the Workbench UI side (2026-12-11) of **workflow composition** and **loops** for the Workbench.
This plan replaces the report's architecture section and roadmap. Everything else in the
report still applies: tags, distribution types, runner, storage, measures and attribution.

## 1. Goal

A user takes a linear workflow (one that ends at the structural model, the mesh or the
simulation), marks some parameters and input data as uncertain, runs it 100–1000 times and gets:
- the statistics of the ensemble, e.g. probability and entropy for structural models, and
  P10/P50/P90 and exceedance maps for simulations;
- optionally, how much of the output spread comes from each step (structural model vs. physics).

## 2. Architecture: generic Workbench building blocks plus WBGeo components

The uncertainty analysis is **not one special component**. It is put together from three generic
Workbench features (UI side) and a few ordinary WBGeo components.

### 2.1 Generic Workbench features (UI sketch)

| | Feature | What it does | Python analogy |
|---|---|---|---|
| W1 | **Workflow composition** | Collapses a workflow into one box. Inputs left open inside become the box's input ports ("workflow ports", new element: ports without a component). Its final result becomes the output port. "Open workflow" shows the inside. | a function `def magic(i1, i2): ...` that calls components |
| W2 | **Loop** | A loop node holds a composed workflow and runs it once per item. A **loop port** delivers the current item and is wired to an input port of the composed workflow. The other inputs stay fixed. | `for i in items: magic(i, fixed)` |
| W3 | **Aggregation** | Collects what the loop produces. The sketch's default is a list. | `res.append(...)` |

These blocks are useful beyond uncertainty, e.g. parameter sweeps, scenario comparisons and
sensitivity analysis. They keep the black-box rule: components don't know they run in a loop,
because the runner does the composition and the looping.

### 2.2 How the uncertainty analysis is assembled from them

```
 ┌───────────────────────────┐            ┌─ LOOP (one iteration per realization) ─────────────────────┐
 │ Uncertainty setup         │            │                                                            │
 │ lists the TAGGED inputs   │  sample    │  loop ports: realization seed (+ later sampled values)     │
 │ found in the workflow;    │── table ──►│        │                                                   │
 │ spread per input or fixed;│            │        ▼                                                   │
 │ N, design, master seed    │            │  [ composed workflow (W1), unchanged ]                     │
 └───────────────────────────┘            │    tagged inputs are perturbed according to their tag      │
                                          │    (generic, per tag kind) before the components see them  │
                                          │        │                                                   │
                                          │        ▼                                                   │
                                          │  accumulator (passed from one ──► [ Update Ensemble ]       │
                                          │  iteration to the next)                                    │
                                          └────────────────────────────────┬───────────────────────────┘
                                                                           ▼
                                                        Structural Model Ensemble / Simulation Ensemble
```

- **No extra component per uncertain input.** The user builds their normal workflow (load input
  data → structural model → ...). Nothing is inserted into it for the uncertainty analysis, so the
  Workbench is not cluttered with perturbation components.
- **The uncertainty setup lists the tagged inputs automatically** (the user's original idea), e.g.
  "surface points (Structural Input Data)" or "fault orientations (Fault Input Data)". For each one
  the user sets a spread or keeps it fixed; the tag provides the kind, the distribution and a
  suggested spread. The setup also takes N, the sampling design and a master seed, and produces a
  **sample table**: one row per realization with a seed per row (later also sampled values of
  tagged scalar parameters, one column each). This replaces `range(42)` in the UI sketch.
- **Generic perturbation per tag kind.** The backend holds one small perturbation function per
  tag kind, e.g. point positions: normal offsets of X, Y, Z; orientations: von Mises-Fisher tilt of
  the pole vector. In each iteration, the tagged inputs are perturbed with the realization's seed
  and the chosen spreads before the components receive them. Components know nothing about it
  (black-box rule). Extending the analysis later (e.g. rock properties) means a new tag plus, if it
  is a new kind, one new perturbation function, never a new component.
- **The loop** runs over the rows of the sample table.
- **Aggregation streams instead of collecting a list.** 1000 structural models at about 30 MB
  each don't fit in memory (the runner keeps every result). Each realization updates an
  **accumulator** (per-cell count array, run table, probe values) and is then dropped. The loop
  needs ports that carry a value from one iteration to the next (`acc = update(acc, result)`).
  This is our reading of the sketch's "loop with ports that are passed through", still to be confirmed.
  **2026-12-17:** Alex's design provides this as an **aggregator**, a setting of the loop
  (`f(result so far, new value)`), not as ports; "Update Ensemble" becomes such an aggregator (3a).
  A "list" option stays useful for small loops.
- The result is a self-contained **ensemble type** (report, "Result storage") with a run table,
  status per run, count array or statistics, and optionally a few full realizations.
- New elements visible in the Workbench are therefore few: the uncertainty setup (sampler and
  loop, depending on how the UI side builds them) and the evaluation (ensemble statistics).

### 2.3 What the tags do

The tags (stage 0) mark which inputs may be varied and how. They decide:
- **which inputs the uncertainty setup lists** for a workflow. For a start only the input data is
  tagged (point positions and orientations of the structural and fault input data);
- **the kind and distribution of the perturbation** and a suggested spread (point positions:
  normal, no default spread; orientations: von Mises-Fisher, 14° = 95 % of the perturbed poles);
- **the group** (structure / mesh / physics) for attribution.

**What the user sets per tagged input (decided 2026-12-15):**
- **Point positions** (`PositionSpread`):
  - a standard deviation **horizontally** (X and Y each) and one **vertically** (Z), in model
    units. Vertical only (horizontal = 0) is the usual choice for layered units from boreholes
    and seismic (GemPy 1.0; Stamm et al. 2019; Roxar RMS). Separate X and Y spreads are not
    offered (no source needs them);
  - the **correlation**: *independent* (every point gets its own shift; MCUE, GemPy 1.0) or
    *per formation* (all points of a formation move by the same shift, so the surface keeps
    its shape; for fault input data: per fault; Stamm et al. 2019).
  - More varied correlation options are left for later (see below).
  - A plain number still means the same spread in all directions, independent.
- **Orientations:** one angle (95 % of the perturbed poles), independent.

**Later: more varied correlation options (noted 2026-12-15, not scheduled).** The two
current options are the two ends of one model, so the following can be added without
changing them. Research: `research_notes/.../input_data_axes_and_correlation.md`.
- **Correlation length:**
  - points of one group (formation) move by a spatially correlated shift. Nearby points move
    similarly, distant points nearly independently;
  - the covariance between two points at distance d is σ² · ρ(d / L), with a variogram
    shape ρ (spherical, exponential or Gaussian) and a correlation length L;
  - L → 0 gives *independent*, L → ∞ gives *per formation*;
  - industry practice: Roxar RMS residuals, Gaussian random field, spherical variogram,
    500 m range in Bárbara et al. 2019;
  - sampling is cheap: one Cholesky factor of the n × n covariance per formation (tens to a
    few thousand points), no field on the grid;
  - in the setup: an extra correlation option "spatial" with L (and optionally the
    variogram shape). Horizontal and vertical shifts could get their own L.
- **Shared part + local part:** a shift per formation plus an independent or spatially
  correlated residual, e.g. as a split of the variance. This is the RMS "trend + residual"
  pattern.
- **Common shift of all formations:** stands for the depth conversion error. One shift for
  the whole table, optionally growing with depth (Stamm et al. 2019: σ 40 → 100 m from the
  top layer to the deepest).
- **Other groups than the formation:** e.g. per borehole or per data source, via an optional
  column in the input table.
- **Fixed ("hard") points:** points that must not move, or a shift held at zero at certain
  points (wells in RMS). Needs an optional column and conditioning of the random field.
- **Correlated orientation perturbations:** a shared tilt per formation. No source for this
  was found.

**Only tagged inputs that actually occur in the workflow are listed.** The setup must not
show the tags of every type, only those of values that really reach a component in the
connected workflow:
- a model without faults has no fault input, so the fault tags never appear;
- an empty tagged field (e.g. no orientations) is not listed;
- later, method-dependent parameters (e.g. interpolation parameters, one class per method)
  are read from the value's actual class, so only the chosen method's parameters appear,
  one entry per group; switching the method rebuilds the list.

The backend resolves tags on values, not types (`tagged_values()`: concrete paths such as
`surface_points` or `interpolation[Strat_Series1].smoothing`). The list itself comes from a
**nominal run**: before the loop, the workflow runs once without perturbation and the hook
(in record mode) notes every tagged value that reaches a component (`TaggedInputHook.found`).
This needs no frontend logic, also catches inputs that are connected but never used, and
yields the nominal model as a reference. (Alternative: the Workbench resolves the values when
the loop is connected, like the pre-checks; faster for the user, but it needs runner support.)
Only what enters a component as an input can be varied; values a component derives
internally (e.g. default interpolation parameters from the data) cannot, by the black-box rule.

The runner needs a hook for this: a tagged value is replaced by its perturbed version before a
component inside the loop body receives it (requirement 7; where exactly: 2.3b). No ports have
to be opened by hand.

### 2.3b Tagged values anywhere in the workflow (decided 2026-12-16)

Today only the input data is tagged, and the prototype perturbs at the box boundary: the hook
(`TaggedInputHook`) is keyed by the names of the composed workflow's inputs. That is too narrow.
Tags will be added to values that live **inside** the workflow (e.g. the variogram range of
Ordinary or Universal Kriging, later rock properties of a simulation builder), so the design
must not depend on tagged values entering from outside. This also answers a question from the
meeting with Alex: in the first sketch the input data components sit outside the box, although
they carry the tags. With the rule below, it no longer matters whether they sit inside or outside.

**Where tagged values enter a composed workflow (the "sources"):**
1. a **port of the box**: a value coming from outside (the input data in the first sketch);
2. a **setting of a component** inside the box: a form value or an unconnected argument (e.g.
   the interpolation method and its parameters per group in Compute Structural Model, stored in
   `StructuralFrameInputOptions_Frame`);
3. the **output of a source component** inside the box, one without connected inputs (e.g. a
   loader inside the box: the file path is a setting, the data is created inside).

**Rule: perturb once per realization, at the source.** A tagged value is perturbed where it
enters the data flow (1–3), never on the edges between components inside the box. Values on
inner edges already derive from the perturbed sources. A hook on every edge would be wrong:
results carry their inputs on (results are self-contained, e.g. the structural frame keeps
the `interpolation_params` per group, of the same tagged class), so the same value would be
perturbed again in every later component: different values in different steps, and a result
that records a value other than the one used.

**Identification:** a tagged value is identified by *(node instance, argument or output port,
field path)*, e.g. *(Compute Structural Model, options, [Strat_Series1].ok.range)*, not by the
name of a box input. The setup lists it under the component's title; the same key stores the
choice in a saved pipeline (requirement 9) and names the column of the sample table.

**Discovery stays the nominal run** (2.3), with the hook in record mode at all sources. Two
refinements:
- **Options with alternatives:** an options object can hold the parameters of several methods
  (`StructuralFrameInputOptions_Frame` has `ok`, `rbf`, `uk`, ... next to `method`). Discovery
  must follow only the active one, otherwise the range of an unused method would be listed. Such
  option models declare their active part (e.g. a method that returns it, which `tagged_values`
  follows); to be designed when the first parameter of this kind is tagged.
- **Automatic values:** a parameter left at "automatic" (e.g. a default range derived from the
  data inside the component) has no value at the source. Either the form resolves the default
  into a concrete value before the run (the smart form already fills defaults from the frame's
  context), or the tag allows a relative spread (e.g. ± 20 % of whatever the component uses).
  Linked to the open question "pinned vs. data-following defaults" (5).

**A new tag kind for numbers: "scalar parameter".** Point positions and orientations are tables
moved or tilted with the realization's seed. A scalar parameter is **replaced by a draw**:
- the setup draws the values and stores them as **columns of the sample table** (one column per
  tagged scalar), so the loop hands them over as loop ports, every realization records its
  values, and sensitivity analysis (SALib, the related student work) can use the sample matrix
  directly;
- distributions with limits taken from the field's constraints (`ge`/`gt` in `Field`):
  lognormal, truncated normal, uniform; a range must stay positive;
- each new distribution needs a plotting style in `DISTRIBUTION_STYLES` (a test enforces it):
  for a number, the density over the parameter value with the nominal value marked;
- per-group parameters: one draw per group, or one shared draw for all groups (the same choice
  as "per formation" for points).

**Consequences for the UI:** the setup lists tagged values by component, inside the box or at
its ports; the editor can mark what is varied where it enters (a symbol on the port, the edge or
the form field). The runner must call the hook at settings and at the outputs of source
components, not only at the box ports (requirement 7).

**Prototype status (generalized 2026-12-16):** `TaggedInputHook` has one call per kind of place:
`hook.port(name, value)` (also `hook(name, value)`), `hook.setting(component, argument, value)`
and `hook.output(component, value)`. A place is a `Source` (kind, name, argument) with the key
"name" or "component.argument", which keys the spreads, `found`, `applied` and
`EnsembleInput.input`; `EnsembleInput.source` keeps the kind (ensembles saved earlier read as
ports). The hook refuses a tagged value that already came out of it under another key, which is
what a hook on a connection inside the workflow would do (also in record mode, so the nominal run
finds the mistake). The prototype now runs the whole workflow inside the box: grid and both
loaders enter as outputs, the default interpolation method as a setting (untagged, to show the
place). Realizations 0–4 of the saved 100-run ensemble come out identical. Still to come: the
active part of options with alternatives and the scalar kind, when the first such value is tagged.

### 2.4 Attribution (structural vs. physics share) as loops

- **Level 1 (one group at a time):** the same assembly, with only the structural inputs or only
  the physics inputs set to uncertain.
- **Level 2, nested design:** an outer loop over about 100 structural samples and an inner loop
  over 2–10 physics samples. The structural model and mesh sit in the outer loop body, so they are
  computed once per structural sample. An aggregator **Compute Variance Shares** reports the
  bias-corrected structural share, the physics share and per-cell share maps.
- **Level 3, grouped Sobol:** the uncertainty setup produces a Saltelli/Sobol table (structural
  realization as one discrete input), and the aggregator computes grouped indices with
  SALib 1.5.x.

Levels 2 and 3 need tagged physics inputs, which are not part of the first, restrictive tag set
(planned, see 2.7). The run table of the Simulation Ensemble records the outer and inner index
(i, j), so the shares follow from it alone.

### 2.5 Relation to the report's options

This is option C (a wrapper over a sub-graph) built from generic parts, with the tags giving
E-style addressing of the uncertain inputs. Option B ("Compute Structural Model Ensemble") becomes
a fallback, needed only if W1–W3 take long. Option A, the Python driver, stays the first step. It
mirrors the same building blocks (sample table, loop, generic perturbation, accumulator), so the
prototype tests the Workbench design before the frontend exists.

### 2.6 Results: ensemble types (discussed 2026-12-15)

**One ensemble type per kind of final result, built so more kinds can be added.** Typed ports
require concrete types (no `Union` ports), so the workflow's final step decides the type:
- **Structural Model Ensemble**: workflows that end with a structural model (the current focus);
- **Simulation Ensemble**: workflows that end with a simulation (planned, see 2.7);
- **Mesh Ensemble**: not now (meshing is mostly a technical step), but the design leaves room
  for it. A workflow that ends with a mesh is rejected by a pre-check until then.

Every ensemble type has the same structure:
- a **shared part** (the same class in every type):
  - the setup: varied inputs with their spreads, the inputs left fixed, N, master seed, the
    steps of the workflow;
  - the run report (`RunReport`: one row per realization with seed, status, failing step,
    cause, perturbation sizes and run time; tracebacks of failed runs);
  - a table of scalars per realization (columns depend on the type), keyed by the
    realization index and, in nested loops, the outer and inner indices (i, j);
  - the convergence history;
  - the nominal result;
- a **type-specific part** with the statistics;
- its own **update component** (`Update ... Ensemble(ensemble, result) -> ... Ensemble`), and its
  own inspectors, plots and exports.

Adding a Mesh Ensemble later means one new type, its update component and its inspectors; the
loop, the hook, the run report and the setup stay unchanged.

**The state carried through the loop is the result itself.** The loop's carry port holds the
ensemble; each realization updates it, then its full result is dropped. There is no separate
accumulator object; "evaluate" means inspectors and plot components on the ensemble. Derived
quantities (probability, entropy, ...) are helper methods, not stored duplicates.

**Implemented 2026-12-15 (backend, not yet registered for the Workbench):**
- `core/uncertainty_components/ensemble_types.py`: `EnsembleRunInfo` (shared part: setup, run
  records, scalars per realization, convergence) and `StructuralModelEnsemble` (grid, units,
  counts, compressed members, nominal result; `add_realization` / `add_lithology` /
  `add_failed`; probability, entropy, cardinality, most likely unit, volume-weighted mean
  entropy, members on the ensemble's cells, medoid);
- `octree_union.py`: union octree and compact octree members (moved from the investigation);
- `ensemble_statistics.py`: the statistics as functions on per-cell counts (replaces
  `StructuralEnsembleAccumulator`);
- `RealizationRecord` is a Pydantic dataclass, so the run records are stored in the ensemble.
- Tests on both grids: counts equal to brute force, members decode exactly, JSON round trip,
  continuing after a round trip.
- Prototype on model 2 (200 runs): the whole ensemble with 179 compressed members and the
  nominal model is 4.0 MB as JSON.
- Plots and report written 2026-12-15 (`ensemble_visualization.py`; the future inspectors, wired up
  in stage 4):
  - `plot_ensemble_2D`: section with a "show" dropdown (nominal model, most likely unit,
    entropy, probability of a unit, number of units), nominal boundaries on top (dashed, with a
    halo in the opposite colour so they read on light and dark colours: white line on entropy
    and probability, dark line on the unit maps);
  - `plot_unit_boundaries_2D`: spaghetti plot, every line in the colour of its unit or fault,
    no background by default (optional: most likely unit), nominal model dashed, medoid red;
  - `plot_ensemble_3D`: cells above an entropy threshold, or surfaces of equal probability of a
    unit (default 0.1 / 0.5 / 0.9, one distinct colour each, with a legend), nominal surfaces faint;
  - `plot_convergence_and_volumes`; `detailed_report` (setup, runs and failures, entropy,
    convergence verdict, medoid, volume table P10/P50/P90 vs nominal, storage).
  - The unit for the probability is a free text field (name or id): the units differ per model,
    so a fixed dropdown cannot list them; an empty or unknown unit gives an error that lists
    the model's units.
- Surfaces per realization (2026-12-15, `ensemble_surfaces.py`): the ensemble also keeps each kept
  realization's unit boundaries (`GeoMeshType.MASKED`) and faults (`FaultMeshType.MASKED`), compressed
  (float32 relative to the grid origin); the spaghetti plot and the nominal boundaries are drawn from
  their sections (smooth, faults included), with the lithology block as fallback. Not kept:
  `UNMASKED` (runs through eroded/faulted parts), `EXTENDED` / `EXTENDED_MASKED` (for meshing),
  `COMBINED` (traced from the lithology block). Model 2 at 50 x 20 x 20: about 75 KB per realization.
  Spaghetti plot (2026-12-15, user): no background by default, every line in the colour of its unit
  or fault. It showed that with independent 20 m spreads on the fault points of model 2, the fault
  closes into a bowl in 38 of 90 realizations (no longer a plane through the model); the lithology
  follows it. With one shift per fault (the existing per-formation option: fault points carry the fault
  name in their formation column) the fault stays a plane: 0 bowls, and 100 of 100 realizations ok
  (the 10 % RBF failures came from fault blocks left with too few points). The prototype now uses it;
  the report says "one shift per fault" for fault input. A plausibility check that rejects implausible
  realizations stays an open question.
  Found on the way and fixed on this branch: mesh extraction failed ("Surface level must be within
  volume data range") in about 5 % of perturbed model 2 realizations, in the per-fault-block fields of
  the extended masked meshes; `marching_cubes_per_element` now returns an empty mesh when the level
  lies outside the field.
- Easy access for follow-up work (2026-12-15, methods, computed on demand): `unit_volumes()` (volume per
  unit and realization), `nominal_volumes()`, `volume_summary()` (mean, std, P10/P50/P90, nominal),
  `cell_table()` (one row per cell: X, Y, Z, volume, entropy, number of units, most likely unit,
  probability of every unit), `cell_centers()`, `realization_lithology(i)` (by realization index),
  units by name in `probability("rock2")` / `unit_id()`, and `run.run_table()` / `run.failure_summary()`.
  In the Workbench these become exports (e.g. CSV, VTK) in stage 4.
- The setup records the distribution and unit of every input; the report says what the spread is,
  e.g. "normal distribution, standard deviation 20 m horizontally (X, Y) and 20 m vertically (Z), one
  shift per fault" or "von Mises-Fisher distribution: 95 % of the perturbed orientations lie within 14°
  of the original (concentration kappa = 101)".
- Try it yourself: `structural_ensemble_prototype.py --realizations 100` runs model 2 and saves the
  ensemble (JSON) and the report; `show_ensemble.py` loads it, prints the report and shows the ten
  plots one by one (the input distributions first) (`--unit`, `--axis`, `--index`). Model 2, 100 realizations with one shift per fault:
  100 of 100 ok, mean entropy 0.195 bits, about 15 MB as JSON with surfaces.
- Registered for the Workbench (2026-12-15, `uncertainty_workbench_components.py`; identifiers to
  confirm with Alex before the PR): the type "Structural Model Ensemble"
  (`wbgeo::structural_model_ensemble`, new palette colour `UNCERTAINTY`, the free yellow of the logo),
  **Load Structural Model Ensemble** (Inputs, from a `.wbgeo_sme` file: gzip-compressed JSON, 8 MB for
  the 100-realization run instead of 16 MB; `ensemble.save(path)` / `StructuralModelEnsemble.load(path)`;
  the prototype writes it), and six inspectors: Detailed Ensemble Report, Plot Ensemble 2D (view
  dropdown, unit as free text), Plot Ensemble Boundaries 2D (spaghetti), Plot Ensemble 3D (entropy or
  probability; levels as text "0.1, 0.5, 0.9"), Plot Ensemble Convergence and Volumes, and Plot Ensemble
  Input Distributions (2026-12-16).
- Input distributions (`distribution_plots.py`): one row per varied input, inputs kept fixed listed
  below. Every `Distribution` has a plotting style in `DISTRIBUTION_STYLES` (a test fails if one is
  missing): normal = density of the shift of one coordinate, 68 % / 95 % ranges shaded, horizontal and
  vertical as two curves when they differ; von Mises-Fisher = density of the tilt angle against the
  original orientation, 95 % angle marked (checked against the angles the perturbation draws). The
  plots take an `EnsembleSetup`, so the future Uncertainty Setup type can reuse them; a stereonet for
  orientations is a possible addition.
- Open for stage 4: the Update ... Ensemble component (works on a copy, since components must not
  modify inputs), exports, and the manual page.

**Structural Model Ensemble, type-specific part:**
- grid, unit names and colours (so the ensemble is readable on its own);
- **counts per cell and unit** (int32): probability, entropy, cardinality and most likely unit
  are derived from them; about 3 MB at 100×40×40 cells and 5 units, independent of N;
- **every realization's lithology block, compressed** (decided 2026-12-15). Measured on model 2:
  zlib compresses a block 88× at 100×40×40 (160 KB → 1.8 KB, 1 ms) and 49× at 50×20×20, so
  1000 realizations take about 2 MB. Complex models compress less; a size limit (then a random
  subset) stays as a safety net. Needed for spaghetti plots, the medoid and later measures
  (topology, conditional entropy, clustering). Alternatives considered: a random subset only,
  reduced values only, seeds only with recomputation (not self-contained);
- scalars per realization: volume per unit; later depth/thickness at chosen points and a
  topology signature;
- representative realizations as full Structural Models (nominal and medoid), e.g. by
  rerunning the medoid's seed, so that "Get Ensemble Member" can return a normal Structural
  Model to mesh and simulate.

**Octree grids (investigated 2026-12-15, `octree_investigation/README.md`).**
- All realizations share the cell hierarchy of the `OctreeGrid`; only the leaves differ.
- Numbered along a Morton curve per base block, every leaf is an interval of finest cells.
  The **union octree** (the union of all realizations' interval starts) is the common
  refinement; counts per unit are carried on it.
- Model 2 test: exactly equal to brute-force counts on the finest grid, at levels 5 and 6.
  1.3–2.6× smaller and 4–8× faster to update than finest-grid counts; the advantage grows
  with the level.
- **Compact storage** of one realization: levels + lithology in Morton order, zlib. 10–17 KB
  at level 5, 39 KB at level 6.
- Octree realizations are slow (14 s at level 5, 41 s at level 6 on model 2), so parallel
  runs matter.
- Recommendation: the union octree for octree ensembles and the compact encoding for their
  members. Octree models then need no pre-check.
- Side finding: on Windows, long loops with many GemPy calls fail with `WinError 206` after
  about 430 GemPy calls (DLL search list overflow). Guarded in the test session
  (`tests/conftest.py`); the guard in core is on branch `jvh_fix_dll_directory_guard` (PR #38).

**Plots and inspectors of the Structural Model Ensemble:**
- done as plot functions (inspectors in stage 4): maps on sections and in 3D (probability per
  unit, entropy, cardinality, most likely unit), spaghetti section with medoid, unit volume
  histograms, convergence plot, detailed report (printed text);
- open: exports (VTK with probability and entropy fields for ParaView, CSV of the cell table and
  the volumes per realization; the access methods above provide the data);
- later: depth/thickness P10–P90 maps, topology frequencies, entropy along a planned borehole.

### 2.7 Simulation in the framework (planned, not worked on now)

Decided 2026-12-15: the current work focuses on structural models and nothing is tagged for
simulation yet. The framework must still accommodate simulations later without a redesign:

- **Propagation and attribution need only the Simulation Ensemble.** Its run table records
  which structural realization each run used (i, j in nested loops). The spread of a quantity
  over all runs is the propagated uncertainty; the variance of the means per structural
  realization is the structural share, the mean variance within one structural realization
  the physics share (2.4). A Structural Model Ensemble updated in the outer loop is optional,
  for looking at the structures and for plotting simulation results against structural values
  (joined by the realization index).
- **What a Simulation Ensemble stores:**
  - quantities of interest: one scalar per run, all runs kept (histograms, cumulative
    distributions, later Sobol indices);
  - probes: time series at given points, all runs kept (envelope plots);
  - field statistics only where all runs share one grid. This is the case for the implicit
    structured mesh (mesh = structural grid with rock types reassigned): mean and standard
    deviation while the loop runs, counts above thresholds (exact probability maps), and the
    runs themselves within a size limit (P10/P50/P90 maps). For unstructured meshes only
    quantities of interest and probes.

  This follows the literature (`research_notes/.../chain_propagation.md`): runs are compared
  through quantities of interest at fixed wells or observation points; per-cell statistics
  only on a grid shared by all realizations (e.g. Wellmann 2010); no paper found maps
  unstructured mesh results onto a common grid. Quantities, probes, field variables, times and
  thresholds are therefore settings of Update Simulation Ensemble, set before the loop.
- **Uncertain simulation parameters, when we get there:**
  - in our own builders, boundary conditions and rock properties are plain fields and can be
    tagged like the input data. Candidates:
    - SfePy hydrothermal builder: `t_top`, `t_bottom`, `p_top`, `p_bottom`,
      `initial_temperature`, rock properties per unit;
    - GOLEM builder: `boundary_pressure`, `boundary_temperature`, `injection_temperature`;
  - this needs a new tag kind "scalar parameter" (normal, uniform, lognormal for
    permeability). The hook and the "list only what occurs" rule stay the same;
  - **custom problem files**: the user marks uncertain values in their own file with a
    placeholder (e.g. `{t_bottom}`), the template approach Dakota uses. WBGeo detects the
    placeholders, lists them in the uncertainty setup and writes the sampled values into a
    copy of the file per run. WBGeo needs no understanding of the file.

## 3. Requirements for the generic loop (to discuss with the UI side)

1. **Iterate over table rows**, with columns as loop ports; not only `range(n)`.
2. **Accumulator ports** carried between iterations, so results can be aggregated while the
   loop runs; results of finished iterations are not kept by the runner.
3. **Failure handling:** failed iterations are expected (random input data can break a model)
   and are not fixed: they are left out of the statistics, and the loop continues. Each failure
   is recorded by the backend function `run_realization` (`core/uncertainty_components/run_report.py`):
   seed, failing step (component), error type, message, short cause, traceback and the largest
   change the perturbation made to each input. `RunReport` groups failures with the same cause,
   compares the perturbation sizes of failed and successful runs and warns above 20 % failures
   (the statistics are then biased towards small changes). The runner only needs to call these
   functions and show the report. A minimum number of successful runs decides overall success.
   Nothing is dropped silently.
4. **Parallel iterations** in separate processes (gmsh is process-global; thread limits).
5. **Progress and cancel** for long loops (a nested chain with SfePy is about 15 h serially).
6. **Nested loops** (loop inside a loop) for the nested attribution design.
7. **Hook for tagged values:** inside the loop body, the runner replaces each tagged value by
   its perturbed version (or, for a scalar parameter, by the value from the sample table) before
   the component receives it, using the realization's seed and the spreads of the uncertainty
   setup. It does so **at the sources** (2.3b): the ports of the box, the settings of the
   components inside it, and the outputs of source components (e.g. a loader inside the box);
   never on the edges between components inside the box. The perturbation functions come from
   the WBGeo backend. The same hook in record mode (nominal run) tells the setup which tagged
   values this workflow actually has; a value that feeds several components gets the same
   perturbed copy in all of them.
8. **Large results** stay on disk and load lazily; only compact ensembles go back to the frontend.
9. **Saved pipelines** store inputs by position; composed workflows and tagged inputs need
   stable references (node instance + argument/field path).
10. **The carried value is not serialized on every iteration.** Every port value in the
    Workbench goes through JSON. If the ensemble on the carry port were serialized after each
    realization, the cost would grow with N². The runner keeps the carried value in memory
    between iterations and serializes it once at the end.
11. **Composed workflows with several outputs**, so that one loop can update a Structural Model
    Ensemble and a Simulation Ensemble side by side (2.7; later).

## 3a. Alex's design of composite components and loops (received 2026-12-17)

Source: `WBGeo composite components.pdf` (14 pages, from Alex, 2026-12-17; local copy in the
user's Downloads, not in the repository). All pictures and results in it come from runs in
WBGeo, so this is a working prototype on the UI side, not a sketch.

**What it contains:**
- **Composite:** a workflow used as one component. Inputs connected to the outside become its
  input ports; it can have several outputs. "Update definition", "Save as new composite" and
  "Turn into loop..." in a bar of the inner workflow; "Parameters as composite inputs..." in the
  context menu.
- **Loop:** a composite that runs its inner workflow once per element. Several list inputs are
  taken element by element (lists of different lengths are an error); single values are used
  in every iteration. With no list input, it runs once.
- **Source:** a setting of the loop; a component that returns a list or *yields* its elements
  (e.g. `count_up(n) -> Iterator[int]`), bound to one input.
- **Aggregator:** a setting of the loop, per output; a function of the result so far and the new
  value (e.g. Add, starting from its parameter value). Without one, every output is a list.
- **Failure policy:** the loop fails (default), skips the failed iteration (it prints a line),
  or passes the error to the aggregators as an `IterationError(message, iteration)` value. If
  every iteration fails, the loop fails.
- **Python export:** a composite becomes a function, a loop a function with a `for` loop around
  it (with `try/except` and the aggregator calls). This mirrors our prototype's structure.
- **"Show iterations"** lists the inputs and results of every run. Nested: a loop inside a
  normal composite (a loop directly inside a loop is not shown).

**How it maps onto this plan:**

| Plan | Alex's design | Fit |
|---|---|---|
| W1 composition, several outputs (req. 11) | composite | yes |
| W2 loop over the sample table (req. 1) | loop; table columns as several lists taken element by element, or a source that yields rows | yes, to confirm for a row that feeds several inputs |
| W3 / accumulator carried between iterations (req. 2) | aggregator as a loop setting | yes, simpler than carry ports: **adopt it** |
| Failed iterations recorded, not dropped silently (req. 3) | failure policy "pass the error to the aggregators" | partly: the error value is too thin (below) |
| Nested loops (req. 6) | loop inside a composite | probably; loop inside a loop to confirm |
| Hook for tagged values at the sources (req. 7) | — | **missing** |
| Parallel, progress, cancel, large results, carried value not serialized each time (reqs. 4, 5, 8, 10) | — | not addressed yet |
| Stable references to nodes inside a composite (req. 9) | — | not addressed yet |

**Consequences for our side (to do once agreed):**
- "Update Ensemble" becomes an ordinary aggregator component: (ensemble so far, new
  realization) → ensemble. The accumulator ports in 2.2 and req. 2 are replaced by this.
- The uncertainty setup becomes a **source** that yields the rows of the sample table
  (realization index, seed, later sampled scalar values).
- We always use the failure policy "pass the error"; the aggregator records the failure in the
  run table (`add_failed`).

**What we need from the UI side (sent as questions, 2026-12-17):**
1. **Hook for tagged values (req. 7)**, e.g. as one more loop setting ("vary tagged inputs per
   the uncertainty setup"): before a component inside the loop receives a tagged value at a
   source (port of the composite, setting of an inner component, output of an inner source
   component), the runner calls a WBGeo backend function with the iteration's row/seed. In record
   mode the same call lists the tagged values of the workflow for the setup.
2. **The aggregator needs the iteration, not only one value.** `add_realization(record, result)`
   needs the result together with the realization index, seed and perturbation sizes. Options:
   an aggregator that receives all outputs of one iteration plus an iteration context (index,
   the source's element), or a context object passed to every aggregator.
3. **A richer error value:** error type, failing component, traceback and the iteration's
   element (seed) next to message and iteration; the same text in the editor and the export.
4. **Memory and run time:** "Show iterations" must not keep 1000 results of ~30 MB (keep inputs
   and status only, or a limit); the aggregated value should not go through JSON after every
   iteration; parallel iterations in processes; progress and cancel.
5. Smaller: does an aggregator signature with `value: X | IterationError` work although union
   ports cannot be connected (`AGENTS.md`, rule 6)? Loop directly inside a loop? How does a saved
   pipeline refer to a node inside a composite?

## 4. Revised roadmap

| Stage | Content | Depends on |
|---|---|---|
| 0 | **Tags**: `Field(json_schema_extra={"uncertainty": ...})` on the inputs that may be varied; tests that tags exist and nothing else changes. **Done (2026-12-11), deliberately restrictive:** only the input data is tagged (surface point positions and orientations of the structural and the fault input data), in `core/uncertainty_components/uncertainty_tags.py`. Interpolation and simulation parameters stay untagged for now (custom simulation input files can describe entirely different problems); a registry for plain component arguments is postponed until it is needed. | – |
| 1 | **Python prototype, structural only, built like the Workbench design:** `UncertaintySpec` schema (spread per tagged input), `sample_table()` (scipy.stats.qmc), the generic perturbation functions per tag kind (normal offsets for point positions, von Mises-Fisher for orientations) as plain backend functions, not components; a composed workflow as a plain function; `run_loop(table, body, accumulator, n_jobs)` with seeds, failure policy and process pool; `StructuralEnsembleAccumulator` (count array → probability, entropy, cardinality, most likely unit + medoid, spaghetti sections, convergence plot). Example on model 2, fast tests on a 5×4×3 grid. **Done (2026-12-11):** backend functions `core/uncertainty_components/perturbation.py` (perturbation per tag kind, `perturb_tagged_inputs` = the hook) and `ensemble_statistics.py` (`StructuralEnsembleAccumulator`: counts → probability, entropy, cardinality, most likely unit, medoid); the readable script `research/uncertainty_analysis/prototype/structural_ensemble_prototype.py` marks which part the Workbench takes over ([WORKFLOW], [SETUP], [LOOP], [HOOK], [ACCUMULATE], [EVALUATE]). Model 2 at 50×20×20, σ = 20 on structural and fault point positions, 14° on orientations: 200 realizations in 2 min (0.6 s each), 13 failed (6.5 %) because the perturbed fault (only 3 points) left too few surface points in a fault block; mean entropy converges at about 0.26 bits after about 100 realizations. | 0 |
| 1b | **Run report for failed realizations (done 2026-12-15, user decision: failures are expected and not fixed, only reported):** `core/uncertainty_components/run_report.py` (`run_realization`, `RunReport`: run table, failure summary grouped by cause, tracebacks file, perturbation sizes ok vs. failed); `TaggedInputHook.applied` records the largest shift/tilt per input. Model 2 since 89ac590 (other order of the random draws): 21 of 200 failed (10.5 %), all in Compute Structural Model, all "too few surface points in a fault block for the thin plate spline kernel"; perturbation sizes of failed and ok runs are about equal, so the failures come from where points land relative to the fault, not from large shifts. | 1 |
| 2 | **Input data in depth:** **done 2026-12-15:** horizontal/vertical spreads and the correlation independent / per formation (`PositionSpread` in `uncertainty_tags.py`, applied in `perturb_point_positions`). Model 2, σ = 20 on structural and fault points, 14° on orientations, 200 runs each: same spread in all directions, independent: 10.5 % failed, mean entropy 0.256 bits; vertical only, independent: 60.5 % failed (in the small fault block, the points of a group can end up at a single X: the model 2 data repeat every X at Y = 0, 500, 1000, so the points lie in one vertical plane and the thin plate spline cannot be fitted); vertical only, per formation: 0 % failed, 0.179 bits; all directions, per formation: 0 % failed, 0.232 bits. **Fault input (2026-12-15):** one shift per fault (the per-formation option; fault points carry the fault name) keeps the fault a plane: 100 of 100 ok on model 2, instead of bowls in 38 of 90 with independent shifts. Still open: spreads per point (optional column); a plausibility check for implausible realizations; **Structural Model Ensemble type done 2026-12-15** (2.6: statistics, plots, report, surfaces per realization, access methods; backend only, Workbench registration and inspectors in stage 4); **octree investigation done 2026-12-15** (union octree, exact; 2.6); more varied correlation options are noted in 2.3 for later (stage 5); decision on pinned vs. data-following default interpolation parameters; topology signatures; realizations that break the stratigraphic order (report or reject; failed runs are already reported, see 1b). | 1 |
| 3 | **Chain (planned, not now; design in 2.7):** implicit mesh + SfePy with probes and common-grid statistics; Simulation Ensemble; tag kind "scalar parameter" for boundary conditions and rock properties of our own builders; placeholders in custom problem files; nested loops and **Compute Variance Shares**; grouped Sobol via SALib 1.5.x. | 1, 2 |
| 4 | **Workbench:** the generic features W1–W3, accumulator ports and the hook for tagged inputs; the WBGeo parts (uncertainty setup, the accumulators, ensemble types and inspectors) as ordinary components; the perturbation functions stay backend functions. Fallback if W1–W3 take long: "Compute Structural Model Ensemble". | 1–3, UI side |
| 5 | More varied correlation options for point positions (correlation length / variogram, shared + local part, common shift of all formations, other groups, fixed points; see 2.3); Unstructured Gmsh re-meshing and GOLEM on a representative subset; SLURM job arrays for HPC; optional OpenTURNS, surrogates, copulas; conditioning on boreholes/thickness; NumPy 2 migration (SALib 1.6, xarray, Zarr). | 3, 4 |

The Python prototype (stage 1) and the generic features (W1–W3) can be built in parallel. The
prototype provides the concrete requirements and test cases for the loop.

## 5. Open questions

**For the Workbench UI / DSL side:**
- *Answered 2026-12-17 by Alex's design (3a): aggregator as a loop setting; loop over several
  lists element by element or over a source; failure policy. Still open: see 3a, questions 1–5.*
- Is "loop with ports that are passed through" meant as accumulator ports between iterations
  (`acc = update(acc, result)`), or as inputs passed into the loop body unchanged? We need both.
- Can a loop iterate over the rows of a table, with columns as loop ports?
- Can the runner perturb tagged inputs inside a loop body (a hook that calls a WBGeo backend
  function before the component receives the input)? Could the frontend list the tagged inputs of
  a composed workflow (via `json_schema_extra`) for the uncertainty setup?
- How do composed workflows and loops behave in the runner: memory (results of finished
  iterations dropped?), parallel execution, progress, cancelling, failed iterations?
- How are composed workflows saved (references to node instances when inputs are stored by
  position)? Can a composed workflow be reused in other pipelines?
- Can loops be nested?
- Can the smart forms show a table of distributions (one row per parameter)? Enums are
  "Unhandled" today.
- Can the runner call the hook not only at the ports of a composed workflow, but also at the
  settings (form values) of components inside it and at the outputs of components without
  inputs (2.3b)? Can a node instance get a stable id for this?
- How should the editor show that a value is varied: a symbol on the port, the edge or the form
  field? Inside or outside the box should both work (2.3b).

**For us:**
- Which output quantities matter for the case studies (temperature at a depth or well,
  breakthrough time)?
- Should default interpolation parameters follow perturbed data, or stay pinned to the nominal
  values?
- Should realizations that change topology be rejected, or kept and clustered?
- A plausibility check for realizations that run but are geologically implausible (e.g. a fault
  that closes into a bowl): which criteria, and report or reject?
- Which tagged inputs to list: from a nominal run with the hook in record mode (our
  preference), or resolved by the Workbench when the loop is connected?
- Which inputs to tag next, after the input data? Tags will also go on values inside the
  workflow (2.3b; e.g. the variogram range of OK/UK); simulation parameters are planned (2.7),
  not now. For options with several methods: how does an options model declare its active part?
- Scalar parameters per group: one draw per group or one shared draw?
- Default N and default spreads; literature ranges per rock property.
- Octree ensembles: investigated (2.6): union octree, exact; no pre-check needed once implemented.
- ~~Store all realizations or only counts plus selected members?~~ Decided 2026-12-15: all
  realizations, compressed (2.6), with a size limit as a safety net.
- Timing of the NumPy 2 migration.
- How do we use the related sensitivity work (parameter ranges, A/B classification,
  SALib setup, HPC job arrays)?
