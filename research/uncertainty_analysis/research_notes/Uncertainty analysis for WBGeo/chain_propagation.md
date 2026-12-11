# Uncertainty propagation through the chain structural geomodel -> mesh -> process simulation

Scope: published end-to-end workflows that carry structural (geometric) model uncertainty through meshing into numerical process simulation (geothermal/hydrothermal, CO2 storage, hydrogeology), with focus on the practical steps relevant to WBGeo (implicit modelling -> structured hex or Gmsh tet mesh -> SfePy or GOLEM/MOOSE). Research budget was limited (about 15 tool calls); items not verified in full text are flagged.

## 1. Which published studies propagate structural uncertainty end to end, and what did they find about structural vs. parameter uncertainty?

### Takeaway
A small but growing set of studies runs the full chain (implicit model ensemble -> automatic mesh per realization -> simulation). Most vary geometry only, with physical parameters held fixed, so a clean variance split "structural vs. parameter" is rarely reported. Where geometry matters (faults connecting wells, layer thickness near convection thresholds), the effects are large (tens of percent in quantities of interest). Where the process is conduction-dominated or the geometric perturbation is small relative to the plume, the effects are negligible.

### Cited Findings
**Geothermal / hydrothermal (closest analogues to WBGeo)**
- Wellmann, Horowitz & Regenauer-Lieb (2010), "Influence of geological structures on fluid and heat flow fields", Proc. 35th Stanford Geothermal Workshop, SGP-TR-188. This is an early implicit-model-to-simulation chain: GeoModeller (potential-field method) -> automatically generated **rectilinear (regular) mesh**, with properties assigned per cell from a template -> SHEMAT coupled fluid and heat flow. It was applied to an ensemble of 20 models of a 2D subset of the North Perth Basin (cell size 200 m x 25 m). A 10 m thickness increase of a permeable layer pushed the system above the critical Rayleigh number and onset of convection, a strongly non-linear response to geometry. Outputs were spatial standard-deviation maps of temperature and of local Peclet numbers (x and z). The authors state structural uncertainty is "in addition to the usual assumption of stochasticity in the petrophysical properties" — [Stanford PDF](https://pangea.stanford.edu/ERE/pdf/IGAstandard/SGW/2010/wellmann.pdf)
- Dashti, Gholami Korzani, Geuzaine, Egert & Kohl (KIT; Geothermics, c. 2023; journal DOI not verified), "Impact of structural uncertainty on tracer test design in faulted geothermal reservoirs". GemPy probabilistic model -> **GeoMeshPy** (their library that cleans GemPy vertices and splits surfaces at faults into patches) -> Gmsh Python API surface fitting -> conforming tet mesh, refined at faults -> **TIGER (MOOSE-based)**, with faults as lower-dimensional elements embedded in Gmsh. There were 50 structural realizations (the dip of an uncertain connecting fault varied by up to ±15°), and all hydraulic and tracer parameters were fixed. Result: up to **26 % difference in peak arrival time and 30 % in peak magnitude** of the breakthrough curve, and the Peclet number ranged 3.4–4.3 because of structure alone. The authors note that structural uncertainty is "typically" handled only as material-property uncertainty, and that generating and meshing many structural models is "highly time consuming" — [KIT repository PDF](https://publikationen.bibliothek.kit.edu/1000152774/157460780); code examples at [GeoMeshPy GitHub](https://github.com/Ali1990dashti/GeoMeshPy/tree/main/Examples)
- Dashti, Grimmer, Geuzaine, Bauer & Kohl (2024), "Developing meshing workflows in Gmsh v4.11 for the geologic uncertainty assessment of high-temperature aquifer thermal energy storage", GMD 17, 3467–3485, doi:10.5194/gmd-17-3467-2024. Gmsh Python API: B-spline surfaces fitted through point clouds, OpenCASCADE Booleans, conforming meshes with size fields at wells, boundaries and faults. The simulator was TIGER/MOOSE. Two cases:
  - Greater Geneva Basin: horizons were perturbed with random noise (±10 m top, ±15 m bottom), 101 geometries were generated and about 11 were simulated. Temperature fields and plume extent (about 40 m after 10 years) were essentially unchanged, so geometric uncertainty had "little thermal effect".
  - DeepStor: 17 fault-position scenarios. Recovery differed by only about 1.5 % between cases, but the closest fault gave up to about 10 % higher well pressure.
  
  Material properties and boundary conditions were fixed; parameter uncertainty and global sensitivity analysis were left for future work. The paper says the complexity of re-meshing has often led studies to simplify or ignore geological uncertainty — [GMD](https://gmd.copernicus.org/articles/17/3467/2024/)
- Daniilidis et al. (2021, Geothermics) ran a full factorial design of **5184 3D reservoir simulations** of two doublets near a fault. A fault can cut system lifetime by >40 % when one doublet is close to it. In this work the fault is a scenario/parameter, not an implicit-model ensemble (based on search snippet; full text not checked) — [TU Delft record](https://repository.tudelft.nl/record/uuid:924243e7-b647-4582-b27e-86ff5336e4cc)
- Degen, Veroy & Wellmann (2022), "Uncertainty quantification for basin-scale geothermal conduction models", Sci. Rep. 12, 4246, doi:10.1038/s41598-022-08017-2. Berlin–Brandenburg basin, reduced-basis surrogate (DwarfElephant, MOOSE-based), global sensitivity analysis with SALib, Bayesian UQ with PyMC, 2D/3D predictive uncertainty maps. This is **parameter** uncertainty on a fixed geometry, not structural — [Nature](https://www.nature.com/articles/s41598-022-08017-2)
- Degen et al. (2022), "3D multi-physics uncertainty quantification using physics-based machine learning", Sci. Rep. Non-intrusive reduced basis applied to the Groß Schönebeck geothermal site (coupled THM). Again a fixed geometry — [Nature](https://www.nature.com/articles/s41598-022-21739-7)
- Witter, Trainor-Guitton & Siler (2019), "Uncertainty and risk evaluation during the exploration stage of geothermal development: A review", Geothermics 78, 233–242, doi:10.1016/j.geothermics.2018.12.011. Interpretation uncertainty between data points dominates measurement error. Multiple interpretations are "more indicative" of possible subsurface scenarios than one final model and should feed decision analysis and value of information (abstract only) — [USGS](https://pubs.usgs.gov/publication/70201781)

**Hydrogeology**
- Bardot et al. (2025), "A seamless geo-flow modelling workflow to tackle structural uncertainty using LoopStructural and MODFLOW", Environmental Modelling & Software 192, 106557. LoopStructural realizations -> **unstructured grids that adapt to each interpretation** -> MODFLOW 6 (full-connectivity / XT3D formulation). Uncertain fault displacement and aquifer sub-crop location; structural parameters are inverted during history matching as an alternative to Bayesian model averaging. The paper argues structural uncertainty is a major but rarely addressed error source because workflows are missing (abstract-level) — [UWA repository](https://research-repository.uwa.edu.au/en/publications/a-seamless-geo-flow-modelling-workflow-to-tackle-structural-uncer/)
- Bardot et al. (2024, Groundwater): multimodel study of fault timing in the Perth Basin; seamless geology-to-flow workflows are the hurdle for multimodel approaches — [TU Delft record](https://repository.tudelft.nl/record/uuid:3a2037c3-4b84-4e8c-8046-2e98f1ed02df)
- Sandia Pierre Shale study (OSTI, c. 2024): **nested sampling**. 100 geological realizations were made, three of them selected (1, 50, 100), and 30 Latin Hypercube samples of flow parameters per realization via Dakota. This design separates structural from parameter variance. Large unstructured meshes (~10^6 cells) were a stated challenge (snippet level) — [OSTI 2430927](https://www.osti.gov/servlets/purl/2430927)

**CO2 storage**
- Legentil, Pellerin, Raguenel & Caumon (2023), "Towards a workflow to evaluate geological layering uncertainty on CO2 injection simulation", Applied Computing and Geosciences 18. Alternative layerings are inserted as a scalar-field level set into an **existing tetrahedral mesh** with the MMG remeshing library. The change is local, which keeps the meshes comparable between scenarios. CO2 injection was simulated in GEOS (per Tetrahedron VII slides) — [record](https://katalog.lib.cas.cz/KNAV/EdsRecord/edo,ejs63047436); [slides](https://tetrahedronvii.cimne.com/slides/Pellerin.pdf); [Legentil PhD thesis, HAL](https://hal.univ-lorraine.fr/tel-04353919v1/document)
- NTNU / SINTEF (MRST-co2lab, IGEMS project): stochastic top-surface realizations. **Top-seal morphology is of great importance** for structural trapping capacity and migration — [IGEMS IJGGC PDF](https://andreas.folk.ntnu.no/papers/igems-ijggc.pdf)
- SAIGUP (SINTEF, ECMOR XII): realistic variation in structural and sedimentological description had a strong influence on production responses — [SINTEF PDF](https://www.sintef.no/globalassets/project/matmora/papers/ecmor-xii-saigup.pdf)
- Pettersson et al. (2023, arXiv 2312.05851): uncertain fault (Vette fault zone, Smeaheia) properties propagated to CO2 leakage estimates through two-phase reservoir simulation — [arXiv](https://arxiv.org/html/2312.05851v1)
- Miocic, Johnson & Bond: uncertainty in fault seal parameters and its effect on CO2 column height and storage capacity (title-level only) — [Solid Earth relations page](https://se.copernicus.org/articles/10/951/2019/se-10-951-2019-relations.html)
- A Solid Earth 2019 paper (vol. 10, p. 1597) generates 200 stochastic realizations per workflow for fault/horizon uncertainty. It recommends carrying structural uncertainty through every later step, including dynamic flow simulation (snippet only; authors not verified) — [Solid Earth PDF](https://se.copernicus.org/articles/10/1597/2019/se-10-1597-2019.pdf)

### Inferences
- The geothermal chain closest to WBGeo is the KIT line of work: GemPy -> GeoMeshPy/Gmsh -> TIGER/MOOSE. It is almost identical to WBGeo's unstructured path (implicit model -> Gmsh tet -> GOLEM/MOOSE), so it is the natural reference to compare against.
- Structural uncertainty matters most when geometry controls **connectivity or a threshold**: fault linkage between wells, layer thickness vs. critical Rayleigh number, top-seal spill points. In smooth conduction problems or small perturbations it is often negligible (Dashti 2024, GGB). An ensemble design should therefore pick quantities of interest that are sensitive to connectivity.
- Very few studies vary geometry and physical parameters jointly. Nested designs (N geometries x M parameter samples, as in Sandia/Dakota) or a Sobol analysis with a structural "scenario index" variable are the gap WBGeo could fill.

### Gaps
- No study was found that reports a variance decomposition (for example Sobol indices) ranking structural against petrophysical uncertainty in one framework for a geothermal doublet. Searches for this were negative.
- Several names suggested in the brief could not be confirmed as end-to-end structural-to-simulation propagation studies within budget: Schaaf & Bond on CO2 with Leapfrog/Petrel, Rühaak, Jacquey/Cacace GOLEM UQ, Thiele, Pyrcz, Juliusson, "Pischke". GOLEM itself (Cacace & Jacquey 2017, Solid Earth) is a THM simulator; no paper using GOLEM with structural ensembles was found.
- Full texts of Bardot 2025, Legentil 2023 and Daniilidis 2021 were not read; their numbers come from abstracts or snippets.

## 2. Meshing per realization: fixed mesh with material reassignment vs. re-meshing; robustness; comparing results across meshes

### Takeaway
Three strategies appear in the literature:
1. A **fixed structured grid with per-cell material reassignment**, which is cheap, trivially robust and easy to compare, but has stair-stepped interfaces and needs thin layers resolved by the cell size.
2. A **fixed-topology grid deformation** (petroleum practice), where vertices move but cell connectivity is kept.
3. **Full conforming re-meshing per realization** (Gmsh, LoopStructural with unstructured MODFLOW grids) or **local remeshing** (MMG level-set insertion).

No study found reports quantitative remeshing failure rates. Results are usually compared through quantities of interest at fixed wells or observation points, not by field interpolation.

### Cited Findings
- **Fixed rectilinear grid with property assignment per cell:** Wellmann et al. 2010 automatically regenerated rectilinear meshes from GeoModeller for SHEMAT/TOUGH2. The grid layout is fixed; for each realization, cells get the properties of the unit at their location — [Stanford PDF](https://pangea.stanford.edu/ERE/pdf/IGAstandard/SGW/2010/wellmann.pdf)
- **Conforming re-mesh per realization (Gmsh):**
  - Dashti 2023 meshed all 50 realizations automatically via GeoMeshPy plus the Gmsh Python API. Pre-processing was needed: removing redundant GemPy vertices and splitting surfaces at faults into separate patches. Faults have to be properly embedded, otherwise lower-dimensional elements end up isolated — [KIT PDF](https://publikationen.bibliothek.kit.edu/1000152774/157460780)
  - Dashti 2024 meshes took about 45–80 s on a laptop (35k nodes / 210k elements for GGB; up to 250k elements with faults). The workflow handles only vertical N–S faults placed at grid points, which limits geometric generality. No mesh failures are reported — [GMD](https://gmd.copernicus.org/articles/17/3467/2024/)
- **Adaptive unstructured grids per interpretation:** LoopStructural -> MODFLOW 6 with unstructured grids that "efficiently adapt to each structural interpretation" — [Bardot 2025](https://research-repository.uwa.edu.au/en/publications/a-seamless-geo-flow-modelling-workflow-to-tackle-structural-uncer/)
- **Local remeshing:** MMG inserts a level-set horizon into an existing tet mesh and limits modifications to a sub-part of the model. Most elements stay identical between scenarios, which eases comparison of CO2 results — [Legentil et al. 2023](https://katalog.lib.cas.cz/KNAV/EdsRecord/edo,ejs63047436); [Pellerin slides](https://tetrahedronvii.cimne.com/slides/Pellerin.pdf)
- **Petroleum practice is grid deformation with fixed topology:**
  - Horizon depth, fault displacement and throw scaling are parameterized and the base grid is deformed, for example in EnKF structural updating — [OSTI](https://www.osti.gov/etdeweb/biblio/1031288); [Emerson/Aarnes](https://www.emerson.com/documents/automation/updating-structural-models-under-uncertainty-en-6119312.pdf)
  - SLB moves vertices without changing topology to speed up structural uncertainty evaluation — [SLB SPE-203902](https://www.slb.com/resource-library/technical-paper/di/spe-203902)
  - The reason given for avoiding regridding: when the grid architecture changes, all cell-referenced parameters must be updated, so history matching usually fixes one interpretation — [RING, Gussow 2011](https://www.ring-team.org/publications/2012/Gussow2011_Structural_Framework_and_Reservoir_Gridding_ext.pdf); [Freeman et al. 2010](https://www.searchanddiscovery.com/documents/2010/40595freeman/)
- **Alternative that avoids moving the grid:** model fault scenarios in a depositional/Cartesian grid ("image dilation") so the production grid is not rebuilt — [Stanford SCRF report](https://pangea.stanford.edu/departments/ere/dropbox/scrf/documents/reports/27/SCRF2014_Report27/SCRF2014_14.Orhun_aydin.pdf)
- **How results are compared:** in practice, at fixed observation points or wells.
  - Dashti 2023: breakthrough curve and pressure at the production well for all 50 realizations, plotted as an envelope of curves.
  - Dashti 2024: recovery and well pressure.
  - Wellmann 2010: per-cell std maps on a common grid. This is possible because the grid is the same for every realization.

### Inferences
- WBGeo's **structured hex path** can follow the Wellmann 2010 pattern directly: one mesh, materials reassigned per realization, so cell-wise mean/std/probability fields come for free and failures are impossible. The cost is interface resolution. The thickness/threshold sensitivity shown by Wellmann 2010 means thin units need cell sizes well below the perturbation amplitude, otherwise stair-casing hides the structural signal.
- WBGeo's **Gmsh tet path** should treat mesh failures as a logged outcome per realization (never silently drop them, which would bias statistics), and evaluate quantities of interest at fixed probe points. For field statistics it should interpolate onto a common regular "statistics grid". The literature gives no recipe here; this is an engineering choice.
- For moderate changes, MMG-style local level-set insertion or vertex deformation keeps the element count and topology stable. That reduces mesh-induced noise between realizations.

### Gaps
- No published failure or success rates for automatic remeshing in structural ensembles were found, and no systematic comparison of the error of a fixed grid with reassignment against conforming re-meshing on the same problem.
- No paper found describes interpolating unstructured-mesh results to a common grid for ensemble statistics.

## 3. Output statistics actually reported

### Takeaway
Reported outputs are mostly:
- **ensembles or envelopes of time series at wells** (breakthrough curves, pressure, recovery);
- **per-cell standard-deviation maps** on fixed grids;
- **ranges or percent differences of scalar quantities of interest**;
- in the Bayesian/surrogate work, **predictive uncertainty maps**.

Exceedance-probability maps and P10/P50/P90 appear more in parameter-UQ and CO2 capacity studies than in structural-chain studies.

### Cited Findings
- Std maps of temperature and of horizontal/vertical Peclet number, used to highlight regions where flow changes with geometry — [Wellmann et al. 2010](https://pangea.stanford.edu/ERE/pdf/IGAstandard/SGW/2010/wellmann.pdf)
- 50 breakthrough curves and 50 pressure curves at the production well. Peak arrival time and magnitude ranges are 26 % / 30 %. Peaks were normalized by the median and correlated with geometric descriptors (fault lengths, dip). A Peclet number was inverted per curve (3.4–4.3) — [Dashti et al. 2023](https://publikationen.bibliothek.kit.edu/1000152774/157460780)
- Recovery-factor differences of about 1.5 %, well pressure up to about +10 %, thermal plume extent — [Dashti et al. 2024](https://gmd.copernicus.org/articles/17/3467/2024/)
- 2D and 3D predictive uncertainty maps of temperature from Bayesian inference with a surrogate — [Degen et al. 2022](https://www.nature.com/articles/s41598-022-08017-2)
- System lifetime reduction (>40 %) across a factorial design — [Daniilidis et al. 2021](https://repository.tudelft.nl/record/uuid:924243e7-b647-4582-b27e-86ff5336e4cc)

### Inferences
- A practical WBGeo output set: per-cell mean, std and P10/P50/P90 on the structured grid or a common statistics grid; exceedance probability `P(T > threshold)`; envelopes (min/max and P10–P90 bands) of time series at user-defined probe points; scatter plots of quantities of interest against structural descriptors (fault dip, layer thickness), which is what the KIT study used to explain variance.

### Gaps
- No structural-chain study found reports exceedance-probability maps explicitly, but such maps are common in geomodel-only uncertainty work.

## 4. Computational cost and its management

### Takeaway
Structural-chain studies use **brute-force Monte Carlo with 20–100 realizations**, limited by meshing plus simulation cost (hours per run). Surrogates such as reduced basis, physics-based machine learning and neural networks exist, but have almost exclusively been built for **fixed geometry**. Geometry-varying surrogates and multilevel Monte Carlo over structural ensembles are largely open research.

### Cited Findings
- Ensemble sizes:
  - 20 models (Wellmann 2010) — [PDF](https://pangea.stanford.edu/ERE/pdf/IGAstandard/SGW/2010/wellmann.pdf)
  - 50 realizations (Dashti 2023); the authors note 50 may not be enough for robust conclusions (per search snippet) — [KIT](https://publikationen.bibliothek.kit.edu/1000152774/157460780)
  - about 11 simulated out of 101 generated, plus 17 fault scenarios (Dashti 2024) — [GMD](https://gmd.copernicus.org/articles/17/3467/2024/)
  - 100 geological realizations x 30 LHS samples, only 3 geologies simulated (Sandia) — [OSTI](https://www.osti.gov/servlets/purl/2430927)
  - 200 realizations (Solid Earth 2019, geomodel only) — [SE](https://se.copernicus.org/articles/10/1597/2019/se-10-1597-2019.pdf)
- Per-run cost:
  - Dashti 2024: about 3–4 h on 12 cores with 62 GB RAM per TIGER run; meshing about 1 min — [GMD](https://gmd.copernicus.org/articles/17/3467/2024/)
  - Dashti 2023: coarsening from 1.35e7 to 6.6e6 elements gave about 2 % relative error and saved >90 min per run — [KIT](https://publikationen.bibliothek.kit.edu/1000152774/157460780)
- **Reduced basis**: speed-ups of four to six orders of magnitude over FE, with full temperature fields — [Degen et al. 2022](https://www.nature.com/articles/s41598-022-08017-2); [EGU2019 abstract](https://meetingorganizer.copernicus.org/EGU2019/EGU2019-15910.pdf?pdf)
- **Non-intrusive reduced basis** (physics-based machine learning, works with any solver such as MOOSE/GOLEM) is described as having "great potential" for UQ — [Degen et al. 2023, GMD 16, 7375](https://gfzpublic.gfz.de/rest/items/item_5025120_4/component/file_5025121/content)
- For **fixed geometries** "no degradation in surrogate quality" is expected. This implies that varying geometry is the hard case — [Degen et al. 2025, Solid Earth 16, 477](https://se.copernicus.org/articles/16/477/2025/)
- A non-intrusive reduced basis was applied to well targeting in The Hague — [EGU23-11067](https://meetingorganizer.copernicus.org/EGU23/EGU23-11067.html)
- **Neural surrogates across geological scenarios:** a recurrent (transformer) R-U-Net surrogate handles realizations from several geological scenarios and faults, inside hierarchical MCMC history matching — [arXiv 2508.16631](https://arxiv.org/html/2508.16631v1)
- **Multilevel Monte Carlo** in a fractured-aquifer (Henry-like) problem gives up to about 100x speed-up by balancing discretization and statistical error. Here the uncertainty is in parameters and fracture properties, not an implicit structural model — [Litvinenko et al., arXiv 2404.18003](https://arxiv.org/html/2404.18003v3)
- Monte Carlo representativeness depends on the dimension of the uncertain parameter space and on model non-linearity (Wang et al. 2023, Geothermics; snippet) — [arXiv 2112.05544](https://arxiv.org/pdf/2112.05544)

### Inferences
- For WBGeo, a realistic first design is 50–200 realizations on a structured grid (cheap and failure-free) with SfePy, then a smaller subset re-meshed in Gmsh and run with GOLEM to check the structured-grid results.
- On a fixed structured grid, the realization changes only the material field. That makes the problem a field-input surrogate (PCE, Gaussian process or reduced basis on a material-indicator field), which is much easier than a geometry-varying-mesh surrogate.
- MLMC levels could be defined naturally as mesh resolutions of the structured grid (coarse hex -> fine hex) or as coarse structured -> fine conforming tet. No published structural-chain example was found.

### Gaps
- No paper found applies multilevel or multifidelity Monte Carlo, or PCE/Gaussian-process surrogates, specifically over implicit structural-model ensembles that are carried to a simulation.

## 5. Is meshing itself treated as an uncertainty source?

### Takeaway
Rarely. Studies typically do one mesh-convergence check on a single realization and then assume that discretization error is negligible relative to structural variability. MLMC is the only framework found that formally balances discretization error against sampling error.

### Cited Findings
- Dashti 2023: mesh size on **fault surfaces** controls accuracy most. They did a relative-error vs. element-count study on one realization and accepted about 2 % relative error for a 2x coarser mesh — [KIT](https://publikationen.bibliothek.kit.edu/1000152774/157460780)
- Dashti 2024: "mesh sensitivity analysis confirmed results were independent of mesh size", with no quantitative error metrics reported — [GMD](https://gmd.copernicus.org/articles/17/3467/2024/)
- Meshing error is often left out of uncertainty studies because it has historically been difficult and time-consuming to analyse in subsurface simulations. Source: a search-result snippet attached to the CO2-layering results; the exact document could not be confirmed (possibly [OSTI 1459831](https://www.osti.gov/pages/servlets/purl/1459831))
- MLMC explicitly balances discretisation and statistical errors — [arXiv 2404.18003](https://arxiv.org/html/2404.18003v3)
- Local remeshing (MMG) is motivated partly by keeping meshes comparable, which reduces mesh-induced differences between scenarios — [Pellerin slides](https://tetrahedronvii.cimne.com/slides/Pellerin.pdf)

### Inferences
- In an ensemble with re-meshing, mesh differences add noise that can be mistaken for structural signal, especially at small structural perturbations: the GGB case shows a small structural effect, and mesh noise could be of the same order. WBGeo could quantify this cheaply in two ways:
  - run the *same* realization on 2–3 resolutions or random mesh seeds, and compare that spread with the structural spread;
  - compare structured vs. conforming-tet results on a subset of realizations.

### Gaps
- No study found reports a mesh-induced variance component next to the structural variance in an ensemble.
