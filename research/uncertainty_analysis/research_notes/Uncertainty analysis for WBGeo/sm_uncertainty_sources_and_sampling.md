# Uncertainty quantification in implicit 3D structural geological modelling: uncertainty sources, parameterization and sampling (state of the art, December 2026)

Research notes for the WBGeo uncertainty component. Written 2026-12-11. About 20 searches and fetches. Full text was read for Pakyuz-Charrier et al. (2018), Grose et al. (2021) and the GemPy v3 docs (gempy_probability, WhatsNewGemPy3). Everything else is based on abstracts or search snippets; where that matters, the claim is marked "(abstract/snippet only)".

## 1. Which uncertainty sources are treated, and how is each parameterized?

### Takeaway
The best-established approach is perturbing input data: interface point positions (normal distribution) and orientations (von Mises-Fisher, sampled on the pole vector), each datum perturbed independently. Fault-network topology and interpretation are a separate research line, mostly from the RING/Caumon group. Interpolation parameters, stratigraphic order and conceptual or method choice are treated far less often and less formally.

### Cited Findings

**Classification of uncertainty**
- Wellmann et al. (2010) sort geological model uncertainty into three groups: data imprecision and quality, inherent randomness, and incomplete knowledge. Results can be shown as borehole histograms or uncertainty maps, and the paper presents this as the basis for "geological data-driven ensemble modelling and inversion". (Abstract only.) Tectonophysics 490, 141–151, DOI 10.1016/j.tecto.2010.04.022 — [record](https://searchworks.jioinstitute.edu.in/articles/edsair__edsair.doi...........236c7662b90a6212c8c6cc788ab83039)
- The standard review is Wellmann & Caumon (2018), "3-D Structural geological models: Concepts, methods, and uncertainties", Advances in Geophysics 59, 1–121, DOI 10.1016/bs.agph.2018.09.001. It covers uncertainty classification, data uncertainty, uncertainty propagation and visualising multiple models; open access on HAL. (Only the table of contents was checked.) — [HAL](https://hal.univ-lorraine.fr/hal-01921494/document)

**Positions of interfaces and contacts (borehole picks, map contacts)**
- Pakyuz-Charrier et al. (2018) recommend the **normal distribution** for locations (Cartesian scalar data) on central-limit-theorem grounds. As alternatives they name the uniform distribution (when little is known about the spread) and the Laplace distribution (for example, the top and bottom of a unit along a drill core, where errors behave exponentially). — [Solid Earth 9, 385–402, 2018, DOI 10.5194/se-9-385-2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- In their graben test model, interfaces are perturbed **isotropically** with a normal distribution centred on the original point, **σ = 25 m**. The value was chosen to match GPS uncertainty and the interface variability reported in earlier studies, and the authors admit it is an approximation "in the absence of specific metrological studies". — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- Older practice: uniform distributions expressed as a ± range on interface location (Wellmann et al. 2010; Wellmann 2013) or on dip and dip direction (Lindsay et al. 2012, 2013; Jessell et al. 2014). In most cases the parameters were "defined arbitrarily", and every observation of the same kind got the same distribution. (This is the 2018 authors' critique of earlier work.) — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- GemPy v3 / gempy_probability: the canonical example makes **only the z-coordinate of one surface point** random, `pyro.sample("mu_top", dist.Normal(prior_mean, 0.02))`, centred on the original z (model in normalised coordinates). In other words, specific inputs are chosen one at a time and given their own priors. — [gempy_probability example 2.2](https://gempy-project.github.io/gempy_probability/examples_basic_geology/2-thickness_problem_gempy.html)

**Orientation data (dip/azimuth)**
- The **von Mises-Fisher (vMF)** distribution is recommended for orientations. It is the spherical counterpart of the normal distribution, symmetric about the mean direction, maximum-entropy, and conjugate to itself. κ (concentration) plays the role of 1/σ²; κ = 0 means uniform on the sphere. Sampling follows Wood (1994), given in their Appendix A. — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- For **anisotropic** orientation scatter, the **Kent** (Fisher–Bingham 5-parameter) distribution is suggested: an elliptical spherical analogue of the bivariate normal. — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- **Sample the pole vector, not the dip vector.** Perturbing dip and dip direction directly distorts the spread. For near-horizontal planes the dip direction becomes uniformly random and the spherical variance tends to 1. For near-vertical planes the spread is underestimated. In the resulting entropy maps this adds artificial "noise". The correct procedure is to perturb the pole with vMF and convert the result back to dip/azimuth. — [Pakyuz-Charrier et al. 2018, Sect. 4.2, Figs. 6–7, 9, 11](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- Value used for fault orientations, and in the Mansfield model for all foliations: vMF **κ = 100** (95 % of draws within about ±10°), chosen to match published field measurement variability (compass/device studies). — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- **Per-point versus per-dataset:** the authors argue that one distribution with identical parameters for every measurement is often wrong. Examples are inputs that are already averages, repeated measurements at one site, and errors that depend on the measured value (scedasticity). They propose a **Bayesian parameterization of the disturbance distribution**: a prior based on measurement studies, updated with repeated field measurements. The draws are then taken from the **posterior predictive** distribution, which they argue is better than drawing from the posterior. This avoids underestimating input dispersion, which would otherwise give "a false sense of confidence". — [Pakyuz-Charrier et al. 2018, Sect. 3, conclusions](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- Inputs are assumed independent: "MCUE may sample from disturbance distributions independently from one another." All inputs are perturbed once and simultaneously for each realization. Correlated perturbations are not treated in this paper. — [Pakyuz-Charrier et al. 2018, Sect. 2–3](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- Lindsay et al. (2012) perturbed **orientation** data to build a model suite for the Gippsland Basin. They introduced "stratigraphic variability" as an uncertainty visualisation and fed it into geophysical inversion as a constraint. (Abstract only.) Tectonophysics 546, 10–27, DOI 10.1016/j.tecto.2012.04.007 — [preprint](https://tectonique.net/references/Lindsay%20et%20al%202012%20uncertainty%20visualisation_inpress.pdf). The follow-up "Geodiversity" paper (Lindsay et al. 2013, Tectonophysics 594, 27–37) analyses the model suite with geometric metrics — [EGU abstract](https://meetingorganizer.copernicus.org/EGU2014/EGU2014-3393.pdf)

**Fault geometry and fault-network topology**
- Cherpeau, Caumon & Lévy (2010) noted that most structural uncertainty methods "only allow for geometrical changes and keep the topology fixed". They proposed stochastic fault networks with **different topologies**, combined with implicit surfaces. C. R. Geoscience 342(9), 687–694, DOI 10.1016/j.crte.2010.04.008 — [journal](https://comptes-rendus.academie-sciences.fr/geoscience/articles/10.1016/j.crte.2010.04.008/)
- Cherpeau et al. (2012, Math. Geosci. 44:147–168) vary the **number of faults, fault geometry and connectivity** (which fault truncates which) and invert for these against flow data. Cherpeau & Caumon (2015, Petroleum Geoscience 21(4), 233–247) add rules for consistent displacement profiles in sparse-data settings. (Snippets only.) — [search summary / HAL](https://hal.univ-lorraine.fr/hal-01276852/document)
- Godefroy et al. (2021) treat the association of sparse fault evidence (2D seismic lines, outcrops) as a **graph problem**. The number of possible scenarios grows with the Bell number, i.e. exponentially. Geological rules prune the graph, and a stochastic sampler draws association graphs (a fault is a clique of evidence nodes). JGR Solid Earth 126(2), DOI 10.1029/2020JB020022 — [HAL](https://hal.univ-lorraine.fr/hal-02562611)
- Taty Moukati et al. (2024, Math. Geosci., DOI 10.1007/s11004-024-10150-9) use a marked point process with interactions, sampled with Metropolis–Hastings, to go from seismic fault likelihood to fault-network scenarios. (Snippet only.) — [HAL](https://hal.univ-lorraine.fr/hal-04513328v1/document)
- LoopStructural faults (Grose et al. 2021): the fault geometry is described by a fault frame, a displacement magnitude with attenuation profiles, and an ellipsoid extent with major and minor axes. The paper's examples use **fixed** displacements (e.g. 500 m), and it calls finding the displacement magnitude and profile "one of the challenges". Uncertainty is only an outlook: the authors suggest testing different slip directions and magnitudes, and using fold-fit metrics as likelihoods in a future inversion. They note that de la Varga & Wellmann (2016) treated only the magnitude of displacement, not its direction, and that Godefroy et al. (2018) used particle swarm optimisation for fault parameters. GMD 14, 6197–6213, DOI 10.5194/gmd-14-6197-2021 — [GMD](https://gmd.copernicus.org/articles/14/6197/2021/gmd-14-6197-2021.html)
- Krajnovich et al. (Solid Earth 2020) propagate uncertainty of fault-zone data with Monte Carlo. A comment in the discussion points out that this was Monte Carlo sampling, not Bayesian inference, a common confusion. (Snippet only.) — [SE preprint se-2020-21](https://se.copernicus.org/preprints/se-2020-21/se-2020-21.pdf)
- Industry practice (reservoir modelling, e.g. Roxar/Emerson RMS): faults and horizons are simulated within **uncertainty envelopes** set by the interpreter. A Solid Earth (2019) case study of the Lubina and Montanazo fields compares envelopes set by the interpreter ("manual") with fixed widths ("constant"). The manual envelopes gave narrower and more consistent gross rock volume results. The uncertainty of the major bounding faults dominated the volume uncertainty. — [Solid Earth 10, 1597, 2019](https://se.copernicus.org/articles/10/1597/2019/); [Roxar workflow article](https://www.emerson.com/documents/automation/article-developing-an-integrated-structural-modelling-workflow-roxar-en-us-189238.pdf)

**Fold geometry and parameters**
- Grose et al. treat fold modelling as a Bayesian inverse problem. The fold geometry is a Fourier series whose parameters (wavelength, shape) get probability density functions, and the posterior is inferred from observations. (Abstract only.) — [HAL hal-01853382](https://hal.univ-lorraine.fr/hal-01853382v1/document)

**Neural-field / implicit neural representation (INR) uncertainty (current, 2026)**
- Gao, Hillier & Wellmann (2026) note that a trained INR is a single deterministic realization. They sample the posterior over **network weights and observational data** with Hamiltonian Monte Carlo in function space, test on a noise-free borehole dataset, noisy well-log picks (Saskatchewan) and a simple normal fault, and report HMC as more accurate than Monte Carlo dropout. They name computational cost for large datasets and networks as the main limitation. Computers & Geosciences 209, 106123, DOI 10.1016/j.cageo.2026.106123 — [RWTH record](https://publications.rwth-aachen.de/record/1026876); [seminar abstract](https://ai-eps.github.io/seminars/2026/uncertainty-hmc-implicit-neural-representations.html)

### Inferences
- A sensible default parameterization for WBGeo: normal distribution on interface coordinates with σ per point or per dataset, and optionally a separate vertical σ for borehole picks; vMF on orientation poles with κ per point or per dataset (κ = 100 ≈ ±10° as a documented default); independent draws. Offer Kent only for anisotropic orientation uncertainty. Sample on poles, never on dip/azimuth.
- A per-point σ/κ column in the input tables, falling back to a per-dataset default, follows the Pakyuz-Charrier recommendation and fits WBGeo's typed inputs (`StructuralInputData`, `FaultInputData`).
- Interpolation parameters (range, nugget, kernel/RBF smoothing, FDI/PLI regularisation weights) and the choice of method are a natural extra "parameter uncertainty" axis. WBGeo's several interpolators also make scenario/method ensembles cheap to build.

### Gaps
- No source found that treats **interpolation parameter uncertainty** (variogram range, nugget, RBF kernel and smoothing, LoopStructural regularisation weights) as a sampled random variable in an implicit geomodel. Wellmann & Caumon (2018) likely discuss it, but the full text was not checked. Kriging variance as an uncertainty index is mentioned in passing by Pakyuz-Charrier et al. (2018).
- **Stratigraphic order / formation assignment** as a random variable: no primary source found within the search budget. map2loop's inference of the stratigraphic column, and sampling of alternative columns, is a likely place to look but was not verified.
- No primary source found on **spatially correlated perturbations** (for example, a whole surface shifted coherently, Gaussian-random-field perturbations of picks). The envelope approach in reservoir tools moves surfaces as a whole, but the details are proprietary.
- **Conceptual/scenario uncertainty** (different fault-network interpretations, onlap versus erosion relations): the RING graph-based fault scenarios exist. No general framework for scenario weighting in implicit tools was found.
- Leapfrog, SKUA-GOCAD and GeoModeller UQ features: no current vendor documentation was fetched. GeoModeller was the MCUE test platform (co-kriging) in Pakyuz-Charrier et al. (2018).

## 2. How do the tools and research groups implement sampling?

### Takeaway
Most implementations still use plain Monte Carlo with perturbed inputs (forward propagation). Bayesian inference with likelihoods, mainly from geophysics (gravity, magnetics) or geological rules such as thickness or fault offset, is the research frontier. GemPy leads it, now with Pyro/PyTorch and NUTS. LoopStructural has no built-in uncertainty module described in its papers.

### Cited Findings
- **MCUE/MCUP (Jessell, Lindsay, Pakyuz-Charrier; Monash/UWA, GeoModeller):** each run perturbs every input once and at the same moment and rebuilds the model. This produces "hundreds to thousands of altered unique data sets". The output is summarised with information entropy, stratigraphic variability and kriging error. The method is applied mostly to geometric (implicit) engines because initial conditions are unknowable for dynamic or kinematic engines. — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- **Information entropy** as the uncertainty index of categorical (lithology) model suites: Wellmann & Regenauer-Lieb (2012), "Uncertainties have a meaning: Information entropy as a quality measure for 3-D geological models", Tectonophysics 526–529, 207–216, DOI 10.1016/j.tecto.2011.05.001 — cited in [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- **de la Varga & Wellmann (2016)**, "Structural geologic modeling as an inference problem: A Bayesian perspective", Interpretation, DOI 10.1190/int-2015-0188.1. Additional geological knowledge enters as likelihood functions, and the posterior is sampled with Metropolis–Hastings MCMC around an implicit forward model (GeoModeller). (Abstract/snippet only.) — [listing](https://www.bohrium.com/paper-details/structural-geologic-modeling-as-an-inference-problem-a-bayesian-perspective/811267916304482304-105711)
- **Wellmann et al. (2018)**, Sandstone greenstone belt, Western Australia, Geol. Soc. London Spec. Publ. 453, 41–56. Combines implicit modelling with probabilistic programming in a Bayesian framework. Integrating additional (geophysical) data "significantly reduces uncertainty". (Abstract only.) — [figshare collection](https://figshare.com/collections/Uncertainty_estimation_for_a_geological_model_of_the_Sandstone_greenstone_belt_Western_Australia_insights_from_integrated_geological_and_geophysical_inversion_in_a_Bayesian_inference_framework/3899719)
- **GemPy 1/2 (legacy):** built on Theano/Aesara and coupled to PyMC3 for sampling. de la Varga et al. (2019), GMD 12, 1–32, DOI 10.5194/gmd-12-1-2019 — [GMD pdf](https://gmd.copernicus.org/articles/12/1/2019/gmd-12-1-2019.pdf); [gempy_probability intro](https://gempy-project.github.io/gempy_probability). *Marked as older: PyMC is no longer supported in v3.*
- **GemPy v3:** moved away from Theano/Aesara because of "discontinued support and frequent dependency issues". "PyMC is no longer supported". Its tensor backend is NumPy, with PyTorch optional. Probabilistic modelling moved to a separate `gempy_probability` package. — [WhatsNewGemPy3](https://www.github.com/cgre-aachen/gempy/blob/main/WhatsNewGemPy3.md)
- **gempy_probability** is built on **Pyro**. The PyTorch backend supplies gradients for gradient-based samplers (HMC/NUTS). Example pattern: compute the model with NumPy, switch to the PyTorch backend, then write a Pyro model with a prior on the z of a surface point (Normal) and a likelihood of the form thickness ~ Normal(simulated thickness, 50) with observations [200, 210, 190]. It is sampled with NUTS (200 samples, 50 warm-up, target_accept 0.9), and `Predictive` gives prior and posterior predictive samples. The "Probabilistic Geophysics" (gravity) example is marked WIP. — [gempy_probability](https://gempy-project.github.io/gempy_probability); [example 2.2](https://gempy-project.github.io/gempy_probability/examples_basic_geology/2-thickness_problem_gempy.html)
- Third-party Bayesian gravity, magnetics and joint inversion on top of GemPy v3 + Pyro (Terranigma "Mineye" tutorials) use a hierarchical per-station likelihood. These are project tutorials, not part of the GemPy API. — [Mineye gravity inversion](https://terranigma-solutions.github.io/Mineye-Terranigma/examples_probabilistic/04_gravity_inversion.html)
- **Derivative-informed MCMC (RWTH):** Liang & Wellmann. A Hessian-informed MCMC method (generalized preconditioned Crank–Nicolson, gpCN) for Bayesian 3D gravity inversion with geological model parameters, benchmarked against random-walk Metropolis–Hastings and HMC on a three-layer synthetic model. A Laplace approximation at the MAP point is used. Math. Geosci. (2021/22) — [Springer s11004-021-09978-2](https://link.springer.com/10.1007/s11004-021-09978-2); [Liang thesis](https://publications.rwth-aachen.de/record/980351/files/980351.pdf); [EGU2020](https://meetingorganizer.copernicus.org/EGU2020/EGU2020-20042.html)
- **HMC over INR weights** (Gao, Hillier & Wellmann 2026), see Section 1 — [RWTH record](https://publications.rwth-aachen.de/record/1026876)
- **LoopStructural:** the fault paper frames multiple realizations and the Bayesian inverse problem only as background and future work. No built-in sampler is described. — [Grose et al. 2021](https://gmd.copernicus.org/articles/14/6197/2021/gmd-14-6197-2021.html)
- **Loop ensemble analysis:** Pirot et al. (2022, GMD 15, 4689) provide indicators for geological uncertainty over a model ensemble, with the open-source tool loopUI. Monte Carlo data perturbation is named as the way to propagate measurement error. — [GMD 15, 4689, 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.pdf)
- **Deterministic geophysical coupling:** Giraud et al. (Solid Earth 15, 63, 2024) integrate automatic implicit geological modelling into a deterministic (level-set) geophysical inversion. Follow-up work (GJI 2025, snippet only) compares prior and posterior ensembles and reports decreasing entropy. — [SE 15, 63, 2024 relations](https://se.copernicus.org/articles/15/63/2024/se-15-63-2024-relations.html); [ResearchGate (GJI)](https://www.researchgate.net/publication/398051282_Structure-based_geophysical_inversion_using_implicit_geological_models)
- **Fault-network sampling (RING/Caumon):** stochastic fault networks with variable topology (2010), inversion against flow data (2012), graph-based sampling of fault scenarios (2021), marked point process with MCMC (2024). See Section 1.

### Inferences
- The clear lineage: plain Monte Carlo perturbation (2010–2019; GeoModeller/MCUE, early GemPy), then MCMC with geological or geophysical likelihoods (2016–), then gradient-based HMC/NUTS through differentiable models (GemPy v3 + Pyro/PyTorch, INR + HMC, 2021–2026).
- WBGeo's interpolators (kriging, RBF, LoopStructural FDI/PLI, neural fields) differ in whether they are differentiable. A first component should treat the modeller as a black box (forward Monte Carlo), consistent with WBGeo's component rules. Gradient-based Bayesian inference would only be possible for the PyTorch-based paths.

### Gaps
- No check of LoopStructural's current (2025–2026) documentation or repository for an uncertainty or ensemble API; not verified.
- No check of map2loop's current options for data perturbation or alternative stratigraphic columns.
- Leapfrog Geo and SKUA-GOCAD: no current vendor documentation of their UQ features was fetched.

## 3. Forward propagation (prior sampling) versus Bayesian/inverse approaches: which first?

### Takeaway
Forward Monte Carlo propagation samples the prior (perturbed inputs) and summarises the ensemble. Bayesian approaches condition the ensemble on extra information through likelihoods and need MCMC/HMC. Forward propagation is the right first step for a workbench. It is also the prerequisite: in the Bayesian workflow it is the prior, and the prior predictive check.

### Cited Findings
- MCUE is "a one-step analysis as opposed to a sequential one", and it is vulnerable to wrong assumptions about the type and size of the disturbance distributions. Its results can be post-processed and compared with other prior knowledge "and update[d] accordingly". This was a light-weight Bayesian step on top of Monte Carlo (Wellmann et al. 2014a). — [Pakyuz-Charrier et al. 2018, Sect. 2](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- de la Varga & Wellmann (2016) frame geomodelling as Bayesian inference rather than a single forward step. Likelihoods encode extra geological knowledge, and the posterior is sampled with MCMC. (Abstract only.) — [listing](https://www.bohrium.com/paper-details/structural-geologic-modeling-as-an-inference-problem-a-bayesian-perspective/811267916304482304-105711)
- Later work by Wellmann's group summarises that the 2016 and 2017 papers showed Bayesian inference "can be used to reduce uncertainty and modeling artifacts" in implicit geomodel ensembles. (Snippet only.) — [search summary; RWTH record](https://publications.rwth-aachen.de/record/823003/files/823003.pdf)
- Monte Carlo and Bayesian inference are easy to confuse: Krajnovich et al. (2020) were corrected in review for calling Monte Carlo sampling "Bayesian". (Snippet only.) — [SE preprint](https://se.copernicus.org/preprints/se-2020-21/se-2020-21.pdf)
- The gempy_probability workflow uses `Predictive` for the **prior predictive**, then NUTS for the posterior. This shows forward sampling as step 1 of a Bayesian workflow. — [example 2.2](https://gempy-project.github.io/gempy_probability/examples_basic_geology/2-thickness_problem_gempy.html)

### Inferences
- Recommended staging for WBGeo:
  1. A "perturb inputs" component (seeded, reproducible) that turns `StructuralInputData` into N realizations.
  2. Run the existing structural modelling component per realization, as a black box.
  3. Ensemble summary components: per-cell lithology probability, information entropy, plus topology and fault-offset statistics.
  4. Later, rejection sampling or importance weighting by simple likelihoods: borehole agreement, thickness ranges, gravity misfit through a simulation component.
  5. Gradient-based MCMC only for differentiable paths.

  Rejection or weighting gives Approximate-Bayesian-Computation-style conditioning without changing the black-box modellers.
- The ensemble must be a self-contained result type (realizations plus the sampling specification and seed). This follows the WBGeo "results are self-contained" rule, so later meshing and simulation can propagate the uncertainty further.

### Gaps
- No source found that systematically compares forward MC with full Bayesian inference for the same implicit model in terms of cost and benefit.

## 4. Typical ensemble sizes and runtime

### Takeaway
Ensembles in the literature are usually hundreds to a few thousand forward realizations. MCMC chains with differentiable models use a few hundred to a few thousand samples on small models. Runtime per realization is the limiting factor, and cost is the stated limitation of HMC on neural fields.

### Cited Findings
- MCUE generates "hundreds to thousands of altered unique data sets". — [Pakyuz-Charrier et al. 2018 abstract](https://se.copernicus.org/articles/9/385/2018/)
- Lubina/Montanazo envelope workflow: **200 realizations** per uncertainty workflow. — [Solid Earth 10, 1597, 2019](https://se.copernicus.org/articles/10/1597/2019/)
- gempy_probability toy model: NUTS **200 samples + 50 warm-up**, 50 prior predictive samples; about 15.6 s of sampling (about 20 s in total) for a 2.5D model at refinement 3 with one random parameter. — [example 2.2](https://gempy-project.github.io/gempy_probability/examples_basic_geology/2-thickness_problem_gempy.html)
- Test-model sizes in MCUE: graben with three interfaces and three foliations per unit and one of each per fault; Mansfield with **281 interface points and 176 foliations** over six units and three faults. — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- HMC over INR weights: "computational efficiency remains a potential challenge in large dataset and network". — [seminar abstract / RWTH](https://ai-eps.github.io/seminars/2026/uncertainty-hmc-implicit-neural-representations.html)

### Inferences
- With forward model times of seconds to minutes (WBGeo kriging/RBF on a regular grid), 100–1000 realizations is feasible on a workstation if they run in parallel. A default of about 100 with a convergence check (running entropy or probability stabilising) seems reasonable. Meshing and simulation of each realization multiplies the cost, so a subset should be selectable (e.g. topology clusters or representative members).

### Gaps
- No systematic convergence study (how many realizations until entropy maps are stable) was found in this search budget. Exact realization counts for Wellmann et al. (2010), Lindsay et al. (2012) and Pakyuz-Charrier et al. (2019) were not extracted.

## 5. Known pitfalls

### Takeaway
The main pitfalls are wrong or underestimated input dispersion, perturbation done on dip vectors, topology changes inside an ensemble (units pinching out, contacts or fault relations changing) that are averaged over unnoticed, and the exponential growth of fault-network scenarios. The literature answers these with topology clustering, rule-based pruning and plausibility checks.

### Cited Findings
- **Topological heterogeneity:** Monte Carlo suites can vary so much in geometry that some plausible models are "conceptually incompatible" (citing Thiele et al. 2016). Pakyuz-Charrier et al. (2019) extract an **adjacency matrix** (which units touch) per model, turn it into a binary topological signature, and cluster with **DBSCAN**. Ignoring this heterogeneity was "detrimental to the accuracy and relevance" of probabilistic and uncertainty-index models. Solid Earth 10, 1663, 2019, DOI 10.5194/se-10-1663-2019 — [SE](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html); [ADS](https://ui.adsabs.harvard.edu/abs/2019SolE...10.1663P)
- **Topological uncertainty** as a concept: Thiele, Jessell, Lindsay, Wellmann & Pakyuz-Charrier (2016), "The topology of geology 2: Topological uncertainty", J. Struct. Geol. 91, 74–87; companion paper "1: Topological analysis", J. Struct. Geol. 91, 27–38. (Abstract only.) — [Scinapse](https://scinapse.io/papers/2510877283)
- A synthetic fault model explored with Monte Carlo on input distributions to quantify topological uncertainty (RWTH thesis/record). (Snippet only.) — [RWTH 823003](https://publications.rwth-aachen.de/record/823003/files/823003.pdf)
- **Dip-vector sampling artefacts:** see Section 1. Dip-vector sampling adds artificial noise to entropy models, and the spread is distorted for horizontal and vertical planes. — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- **Underestimating dispersion** "artificially decreases the output uncertainty… may give a false sense of confidence and lead to poor decision-making". — [Pakyuz-Charrier et al. 2018](https://se.copernicus.org/articles/9/385/2018/se-9-385-2018.pdf)
- **Fixed topology:** most methods change only geometry and keep the topology fixed, which underestimates fault uncertainty. — [Cherpeau et al. 2010](https://comptes-rendus.academie-sciences.fr/geoscience/articles/10.1016/j.crte.2010.04.008/)
- **Combinatorial explosion** of fault scenarios (Bell number). Geological rules are needed to prune it, and even restrictive rules leave "a large number of plausible fault networks". — [Godefroy et al. 2021](https://hal.univ-lorraine.fr/hal-02562611)
- **Fault displacement profile** is hard to determine and not sampled in LoopStructural 1.0. — [Grose et al. 2021](https://gmd.copernicus.org/articles/14/6197/2021/gmd-14-6197-2021.html)

### Inferences
- For WBGeo, the specific risks are these:
  - Perturbed picks that invert the stratigraphic order at a borehole, which makes units vanish.
  - UCK/isovalue ordering failures (WBGeo already raises a clear error for vanishing formations, PR #34). In an ensemble these must become a **rejected or flagged realization**, not a crash.
  - Fault offsets or activity that change topology.
  - Octree versus regular grids in the ensemble statistics.
- A plausibility check per realization (order of interface depths per borehole preserved, all units present, same unit adjacency or contact graph as the reference model) together with an acceptance rate in the result would cover the documented pitfalls. Rejecting realizations that change the topology changes the prior, so this should be reported and made optional (keep and cluster, or reject).

### Gaps
- No quantitative reports of rejection rates for invalid realizations were found in the literature within this budget.
- Treatment of **vanishing units** specifically (as opposed to general topology change) was not found as a named topic. It is covered implicitly by the adjacency-matrix analysis.
