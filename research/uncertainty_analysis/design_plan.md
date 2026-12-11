# Uncertainty analysis in WBGeo: design plan

Status: rough plan, 2026-12-11. It builds on the research report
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
 ┌──────────────────────┐   sample table    ┌─ LOOP (over the table rows) ──────────────────────────────┐
 │ Sample Parameters    │  (one row = one   │                                                           │
 │ distributions, N,    │──── realization) ─►  loop ports = columns ──► [ composed workflow (W1) ]       │
 │ design (MC/LHS/Sobol)│                   │   e.g. smoothing, permeability,       │                   │
 │ master seed          │                   │   data seed                           ▼                   │
 └──────────────────────┘                   │                         result of this realization        │
                                            │                                       │                   │
                                            │   accumulator (passed from one ──► [ Update Ensemble ]     │
                                            │   iteration to the next)                                  │
                                            └───────────────────────────────────────┬───────────────────┘
                                                                                    ▼
                                                                 Structural Model Ensemble /
                                                                 Simulation Ensemble (statistics)
```

- **Sample Parameters** is an ordinary component. It takes a list of uncertain parameters
  (name, distribution, bounds), N, the sampling design and a master seed, and returns a
  **sample table** with one row per realization, one column per parameter, plus a seed per row.
  This replaces `range(42)` in the UI sketch. It handles several parameters at once, Latin
  hypercube and Sobol designs, and reproducibility.
- **The loop** runs over the rows. Each column is one loop port, wired to the matching input
  port of the composed workflow.
- **Input-data uncertainty** becomes an ordinary component inside the composed workflow:
  **Perturb Input Data** (σ on positions, optionally z only; von Mises-Fisher on orientation
  poles). It takes its seed and spreads from loop ports. The literature calls this the main
  structural uncertainty source.
- **Aggregation streams instead of collecting a list.** 1000 structural models at about 30 MB
  each don't fit in memory (the runner keeps every result). Each realization updates an
  **accumulator** (per-cell count array, run table, probe values) and is then dropped. The loop
  needs ports that carry a value from one iteration to the next (`acc = update(acc, result)`).
  This is our reading of the sketch's "loop with ports that are passed through", still to be confirmed.
  A "list" option stays useful for small loops.
- The result is a self-contained **ensemble type** (report, "Result storage") with a run table,
  status per run, count array or statistics, and optionally a few full realizations.

### 2.3 Where the parameter tags come in

In the UI sketch the user chooses which values vary by opening ports. Most uncertain values are
not ports today but fields inside "Modify Parameters" (e.g. the range of group 2, the
permeability of one unit). So we need **parameter ports**: single fields of an option object
exposed as an input port of the composed workflow. The tags decide:
- **which fields may become parameter ports** (A set offered by default, B scenarios on request,
  technical C parameters never);
- **the suggested distribution** when one is wired to the sampler (unit, hard bounds, kind, and
  a default spread relative to the nominal value);
- **the group** (structure / mesh / physics) for attribution.

This keeps your "automatic list" idea. When you open a composed workflow for an uncertainty
analysis, the frontend can list all tagged fields inside it and offer them as ports with one click.

### 2.4 Attribution (structural vs. physics share) as loops

- **Level 1 (one group at a time):** the same assembly, with only structural or only physics
  parameters in the sample table.
- **Level 2, nested design:** an outer loop over about 100 structural samples and an inner loop
  over 2–10 physics samples. The structural model and mesh sit in the outer loop body, so they are
  computed once per structural sample. An aggregator **Compute Variance Shares** reports the
  bias-corrected structural share, the physics share and per-cell share maps.
- **Level 3, grouped Sobol:** Sample Parameters produces a Saltelli/Sobol table (structural
  realization as one discrete input), and the aggregator computes grouped indices with
  SALib 1.5.x.

### 2.5 Relation to the report's options

This is option C (a wrapper over a sub-graph) built from generic parts. The tags give E-style
parameter addressing. Option B ("Compute Structural Model Ensemble") becomes a fallback, needed
only if W1–W3 take long. Option A, the Python driver, stays the first step. It mirrors the same
building blocks, so the prototype tests the Workbench design before the frontend exists.

## 3. Requirements for the generic loop (to discuss with the UI side)

1. **Iterate over table rows**, with columns as loop ports; not only `range(n)`.
2. **Accumulator ports** carried between iterations, so results can be aggregated while the
   loop runs; results of finished iterations are not kept by the runner.
3. **Failure handling:** a failed iteration is recorded (status, error message) and the loop
   continues. A minimum number of successful runs decides overall success. Nothing is dropped
   silently.
4. **Parallel iterations** in separate processes (gmsh is process-global; thread limits).
5. **Progress and cancel** for long loops (a nested chain with SfePy is about 15 h serially).
6. **Nested loops** (loop inside a loop) for the nested attribution design.
7. **Parameter ports:** expose single fields of option objects (e.g. `rbf.smoothing` of one
   group) as workflow ports.
8. **Large results** stay on disk and load lazily; only compact ensembles go back to the frontend.
9. **Saved pipelines** store inputs by position; composed workflows and parameter ports need
   stable references (node instance + argument/field path).

## 4. Revised roadmap

| Stage | Content | Depends on |
|---|---|---|
| 0 | **Tags**: `Field(json_schema_extra={"uncertainty": ...})` on the parameter models, plus a registry for plain arguments; tests that tags exist and types still round-trip. No change in behaviour. | – |
| 1 | **Python prototype, structural only, built like the Workbench design:** `UncertaintySpec` schema, `sample_parameters()` (scipy.stats.qmc), a composed workflow as a plain function, `run_loop(table, body, accumulator, n_jobs)` with seeds, failure policy and process pool; `StructuralEnsembleAccumulator` (count array → probability, entropy, cardinality, most likely unit + medoid, spaghetti sections, convergence plot). Example on model 2, fast tests on a 5×4×3 grid. | 0 |
| 2 | **Perturb Input Data** component (Normal, vMF); decision on pinned vs. data-following default parameters; scenario variables (B tags); topology signatures. | 1 |
| 3 | **Chain:** implicit mesh + SfePy with probes and common-grid statistics; `SimulationEnsembleAccumulator`; nested loops and **Compute Variance Shares**; grouped Sobol via SALib 1.5.x. | 1, 2 |
| 4 | **Workbench:** the generic features W1–W3, accumulator ports and parameter ports; the WBGeo components (Sample Parameters, Perturb Input Data, the accumulators, ensemble types and inspectors) as ordinary components. Fallback if W1–W3 take long: "Compute Structural Model Ensemble". | 1–3, UI side |
| 5 | Unstructured Gmsh re-meshing and GOLEM on a representative subset; SLURM job arrays for HPC; optional OpenTURNS, surrogates, copulas; conditioning on boreholes/thickness; NumPy 2 migration (SALib 1.6, xarray, Zarr). | 3, 4 |

The Python prototype (stage 1) and the generic features (W1–W3) can be built in parallel. The
prototype provides the concrete requirements and test cases for the loop.

## 5. Open questions

**For the Workbench UI / DSL side:**
- Is "loop with ports that are passed through" meant as accumulator ports between iterations
  (`acc = update(acc, result)`), or as inputs passed into the loop body unchanged? We need both.
- Can a loop iterate over the rows of a table, with columns as loop ports?
- Can single fields of option objects ("Modify Parameters") become ports of a composed workflow?
  Could the frontend list the tagged fields (via `json_schema_extra`) and offer them as ports?
- How do composed workflows and loops behave in the runner: memory (results of finished
  iterations dropped?), parallel execution, progress, cancelling, failed iterations?
- How are composed workflows saved (references to node instances when inputs are stored by
  position)? Can a composed workflow be reused in other pipelines?
- Can loops be nested?
- Can the smart forms show a table of distributions (one row per parameter)? Enums are
  "Unhandled" today.

**For us:**
- Which output quantities matter for the case studies (temperature at a depth or well,
  breakthrough time)?
- Should default interpolation parameters follow perturbed data, or stay pinned to the nominal
  values?
- Should realizations that change topology be rejected, or kept and clustered?
- Are B scenarios (method, fault activity) part of phase 1?
- Default N and default spreads; literature ranges per rock property.
- Octree ensembles in phase 1, or blocked with a pre-check?
- Store all realizations (uint8 lithology stack) or only the counts plus selected members?
- Timing of the NumPy 2 migration.
- How do we use the related sensitivity work (parameter ranges, A/B classification,
  SALib setup, HPC job arrays)?
