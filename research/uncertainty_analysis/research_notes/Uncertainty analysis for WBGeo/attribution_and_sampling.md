# Attributing output uncertainty to input groups in chained simulations (structural model -> mesh -> process simulation), and sampling designs / run counts

Scope note: researched 2026-12-11 with 18 web searches/fetches. Citations marked **[verified]** were confirmed in search results this session. Citations marked **[bibliographic, not re-verified]** are standard references whose DOI comes from the researcher's bibliographic knowledge and was not re-confirmed online in this session; the report writer should spot-check them before final publication. Formulas marked "(standard result)" are textbook statistics derived here, not quoted from a single source.

---

## 1. Variance-based GSA: Sobol indices, grouped indices, total effects, estimators, cost; Shapley effects; categorical and random-field inputs

### Takeaway
Grouped (multidimensional) Sobol indices answer the WBGeo question directly: treat "everything that varies the structural model" as one group G_S and "physical parameters" as group G_P, and estimate S_{G_S}, S_{G_P}, total effects and their interaction. A whole structural realization can be one discrete factor (a "macro-parameter"/"trigger" index into a pre-generated ensemble), because Sobol theory only needs independent inputs, not continuous ones. With two independent groups, a pick-freeze design costs about N(G+2) = 4N runs (3N suffice when using S_{G_S} = 1 - T_{G_P}), with N typically 500-2000.

### Cited Findings

**Definitions (standard ANOVA/Sobol framework)**
- For independent inputs X = (X_1..X_k), Var(Y) decomposes uniquely (Hoeffding/Sobol decomposition); first-order index S_i = Var(E[Y|X_i]) / Var(Y); total-effect index T_i = E[Var(Y|X_~i)] / Var(Y) = 1 - Var(E[Y|X_~i])/Var(Y). The total-order index was proposed by Homma & Saltelli to capture the first-order effect of an input jointly with all its interactions — [Puy et al., total-order estimator comparison (arXiv 2009.01147)](https://arxiv.org/abs/2009.01147); overview at [Wikipedia: Variance-based sensitivity analysis](https://en.wikipedia.com/wiki/Variance-based_sensitivity_analysis).
- Homma, T. & Saltelli, A. (1996) "Importance measures in global sensitivity analysis of nonlinear models", Reliab. Eng. Syst. Saf. 52(1):1-17 — [doi:10.1016/0951-8320(96)00002-6](https://doi.org/10.1016/0951-8320(96)00002-6) **[bibliographic, not re-verified]**.
- Sobol', I.M. (2001) "Global sensitivity indices for nonlinear mathematical models and their Monte Carlo estimates", Math. Comput. Simul. 55:271-280 — [doi:10.1016/S0378-4754(00)00270-6](https://doi.org/10.1016/S0378-4754(00)00270-6) **[bibliographic, not re-verified]**. This paper also defines indices for *subsets* of variables (S_u for a group u), i.e. the closed index Var(E[Y|X_u])/Var(Y).

**Grouped indices**
- Jacques, Lavergne & Devictor (2006) "Sensitivity analysis in presence of model uncertainty and correlated inputs", Reliab. Eng. Syst. Saf. 91(10):1126-1134: proposes multidimensional (group) sensitivity indices that measure the effect of a group of inputs, with an estimation method; motivated by (a) model uncertainty and (b) correlated inputs — groups of correlated variables are treated as one factor — [EconPapers record](https://econpapers.repec.org/RePEc:eee:reensy:v:91:y:2006:i:10:p:1126-1134); [IDEAS](https://ideas.repec.org/a/eee/reensy/v91y2006i10p1126-1134.html) **[verified]**. DOI 10.1016/j.ress.2005.11.047 **[bibliographic, not re-verified]**.
- Group index for group u: S_u^closed = Var(E[Y|X_u])/Var(Y); T_u = 1 - Var(E[Y|X_~u])/Var(Y). For two complementary independent groups (G_S, G_P): S_{G_S} + S_{G_P} + S_{G_S,G_P} = 1, T_{G_S} = 1 - S_{G_P}, T_{G_P} = 1 - S_{G_S}, interaction share = T_{G_S} - S_{G_S} = T_{G_P} - S_{G_P} (standard result following from the Sobol decomposition, Sobol 2001 above).

**Estimators and cost**
- Saltelli, Annoni, Azzini, Campolongo, Ratto & Tarantola (2010) "Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index", Computer Physics Communications 181(2):259-270, [doi:10.1016/j.cpc.2009.09.018](https://doi.org/10.1016/j.cpc.2009.09.018) — compares existing practices for the total index and recommends design/estimator — [JRC repository](https://publications.jrc.ec.europa.eu/repository/handle/JRC52955) **[verified]**.
- Design (radial/pick-freeze, Saltelli 2002/2010): two independent N x k base matrices A, B; for each factor (or group) i, matrix A_B^(i) = A with column(s) i taken from B. Cost N(k+2) model runs gives all S_i and T_i; Saltelli (2002) "Making best use of model evaluations to compute sensitivity indices", Comput. Phys. Commun. 145:280-297, [doi:10.1016/S0010-4655(02)00280-1](https://doi.org/10.1016/S0010-4655(02)00280-1) **[bibliographic, not re-verified]**; second-order indices cost N(2k+2).
- Estimators (as given in Saltelli et al. 2010, [doi:10.1016/j.cpc.2009.09.018](https://doi.org/10.1016/j.cpc.2009.09.018), formulas from bibliographic knowledge):
  - First order (Saltelli 2010): V_i ≈ (1/N) Σ_j f(B)_j [ f(A_B^(i))_j - f(A)_j ]
  - Total (Jansen 1999): V·T_i ≈ (1/(2N)) Σ_j [ f(A)_j - f(A_B^(i))_j ]^2 ; Jansen, M.J.W. (1999) Comput. Phys. Commun. 117:35-43, [doi:10.1016/S0010-4655(98)00154-4](https://doi.org/10.1016/S0010-4655(98)00154-4) **[bibliographic, not re-verified]**.
  - For a group, the same formulas apply with all columns of the group swapped together.
- Puy, Becker, Lo Piano & Saltelli (2022) "A comprehensive comparison of total-order estimators for global sensitivity analysis", Int. J. Uncertainty Quantification, [doi:10.1615/Int.J.UncertaintyQuantification.2021038133](https://doi.org/10.1615/Int.J.UncertaintyQuantification.2021038133): the most accurate for factor prioritisation are Razavi & Gupta's, Jansen's or Janon/Monod's; for approximating the true total index Jansen's, Janon/Monod's or Azzini & Rosati's; the rest "lag considerably behind" — [arXiv 2009.01147](https://arxiv.org/abs/2009.01147) **[verified]**.

**Shapley effects (dependent inputs)**
- Owen (2014) established the link between game-theoretic Shapley values and Sobol indices; Song, Nelson & Staum (2016) proposed an estimation algorithm; Sobol indices are hard to interpret with dependent inputs, Shapley effects allocate a share of output variance to each input (interactions and dependence shared fairly) — [Iooss & Prieur, arXiv 1707.01334](https://arxiv.org/abs/1707.01334v1); [Benoumechiara & Elie-Dit-Cosaque, arXiv 1801.03300](https://arxiv.org/pdf/1801.03300) **[verified]**. Primary refs: Owen, A.B. (2014) SIAM/ASA J. Uncertainty Quantification 2:245-251, [doi:10.1137/130936233](https://doi.org/10.1137/130936233); Song, Nelson & Staum (2016) SIAM/ASA JUQ 4:1060-1083, [doi:10.1137/15M1048070](https://doi.org/10.1137/15M1048070) **[bibliographic, not re-verified]**.
- Shapley estimation needs large Monte Carlo samples (cost grows with number of inputs/permutations) — [arXiv 1801.03300](https://arxiv.org/pdf/1801.03300) **[verified]**.
- Jacques et al. (2006) alternative for correlated inputs: group the correlated variables and compute grouped indices — [arXiv 1707.01334 citing Jacques et al.](https://arxiv.org/pdf/1707.01334) **[verified]**.

**Spatial / random-field inputs as one factor ("macro-parameter", "trigger", "map labelling")**
- Lilburne & Tarantola (2009) "Sensitivity analysis of spatial models", Int. J. Geographical Information Science: spatial inputs are represented as random map realisations associated with scalar values (labels) and sampled alongside the scalar inputs in the Sobol design; indices computed either for a spatial average output or per location — [CORE PDF](https://core.ac.uk/download/52630826.pdf); [record](https://www.bohrium.com/paper-details/sensitivity-analysis-of-spatial-models/811901595749974017-71) **[verified]**.
- Crosetto & Tarantola (2001) "Uncertainty and sensitivity analysis: tools for GIS-based model implementation" is the related earlier work (introduced the "trigger parameter" idea per bibliographic knowledge) — [search record](https://publications.jrc.ec.europa.eu/repository/handle/JRC33571) **[title verified; "trigger" terminology NOT verified this session]**.
- Iooss & Ribatet (2009) "Global sensitivity analysis of computer models with functional inputs", Reliab. Eng. Syst. Saf. 94:1194-1204: treats the functional/stochastic input (e.g. random field seed) through joint (mean + dispersion) metamodels — "macroparameter"/"scenario" style; Marrel, Iooss, Da Veiga & Ribatet (2012) Statistics and Computing 22:833-847 extend this to GP joint models for stochastic codes — [arXiv 0802.0443](https://arxiv.org/pdf/0802.0443); [HAL](https://hal.archives-ouvertes.fr/hal-00525489); [functional inputs ar5iv 0802.1009](https://ar5iv.arxiv.org/html/0802.1009) **[verified]**.
- Spatial-input GSA in flood/hydrology work uses "map labelling" plus block and site sensitivity indices to handle spatial autocorrelation and scale — [Saint-Geours et al., HAL 01209141](https://hal.archives-ouvertes.fr/hal-01209141) **[verified]**; few studies do GSA for spatially distributed models because of computational cost — [Herman et al. 2013, HESS 17:2893](https://hess.copernicus.org/articles/17/2893/2013/hess-17-2893-2013.pdf) **[verified]**.

**Model/scenario uncertainty (discrete alternatives, e.g. interpolation method choice)**
- Dai & Ye (2015) "Variance-based global sensitivity analysis for multiple scenarios and models...", J. Hydrology 528:286-300: derives variance-based indices across multiple models and scenarios (hierarchical law of total variance), using sparse-grid collocation to cut cost; ignoring model/scenario multiplicity biases parameter importance — [PDF](https://people.sc.fsu.edu/~mye/pdf/paper51.pdf) **[verified]**.
- Process sensitivity index: Dai, Ye, Walker et al. (2017) integrate model averaging (alternative process models) with variance-based GSA — [OSTI record](https://www.osti.gov/pages/biblio/1376306-new-process-sensitivity-index-identify-important-system-processes-under-process-model-parametric-uncertainty) **[verified]**; applied to Hanford 300 Area groundwater and an Amazon watershed (parameters, models, climate scenarios) — [HESS 24:4971 (2020)](https://hess.copernicus.org/articles/24/4971/2020/) **[verified]**; comparison of approaches embedding model and parameter uncertainty in WRR 2024 — [DOAJ](https://doaj.org/article/1dda321492fc4e21ae2e98cb7d470987) **[verified]**.

### Inferences
- **Recommended WBGeo formulation:** define two (or three) groups: G_S = structural inputs (all perturbations of interface points/orientations/fault params + RNG seed of the structural sampler), optionally G_M = meshing choices, G_P = physical parameters (conductivities, permeabilities, BCs). Discrete alternatives (interpolator choice, fault-network scenario) are an extra categorical factor or a group member. Sobol pick-freeze works for categorical factors as long as inputs are independent and the factor has a probability distribution (e.g. uniform over scenarios).
- **Macro-parameter implementation in an ensemble runner:** pre-generate (or lazily generate with deterministic seed) M structural realizations; the structural "input" of a run is an integer index ξ ~ U{1..M}. "Freezing" G_S in a pick-freeze pair means reusing the same realization (and therefore the same mesh) — which makes caching structural model + mesh per ξ attractive: with the Saltelli design, the A_B^(P) matrix reuses the structural realization of A, so only the simulation step reruns. M should be large compared with the number of distinct ξ drawn (finite-ensemble indices measure sensitivity w.r.t. that ensemble).
- **Cheapest design for two groups:** runs on A, B and A_B^(G_P) (= structural from A, physics from B) give S_{G_S} (closed first-order, via the pair A and A_B^(G_P) sharing G_S), T_{G_P}, and S_{G_P} needs A_B^(G_S) or the Saltelli first-order estimator with B. So 3N gives S_{G_S} and T_{G_P}; 4N gives all four quantities. With N = 500-1000 that is 1,500-4,000 full chain runs, but only N-2N structural/meshing runs if realizations are cached.
- Shapley effects are only needed if structural and physical inputs are dependent (e.g. physical properties assigned per lithology whose geometry changes — still independent if property distributions do not depend on geometry). If they are independent, grouped Sobol indices and Shapley effects of the two groups coincide in the sense that interaction is split half-half in Shapley (standard property of Shapley effects; Owen 2014).
- PCE is poorly suited for the discrete realization index ξ (no smooth dependence); use MC/QMC Jansen estimators directly, or the joint-metamodel approach (Iooss & Ribatet; Marrel et al. 2012): fit mean and dispersion of Y as functions of physical parameters, treating the structural realization as an uncontrolled stochastic input, and read off the structural share as the dispersion component.

### Gaps
- Could not open Crosetto & Tarantola (2001) to confirm the exact "trigger parameter" wording; terminology attribution is from memory.
- No source found that applies grouped Sobol indices specifically to a geological-structure -> mesh -> simulation chain; the closest are Degen/Wellmann works (Section 6 of notes below, under surrogates) and Dai & Ye style hierarchical frameworks.

---

## 2. Nested (double-loop) Monte Carlo and the law of total variance

### Takeaway
Var(Y) = Var_S(E[Y|S]) + E_S[Var(Y|S)] splits output variance into a "structural" part (variance of the conditional mean over structural realizations) and a "physical-given-structure" part. A double loop with N_S outer structural realizations and N_P inner physical samples costs N_S x N_P runs and gives a biased (upward) estimator of the structural part unless corrected; the Sobol pick-freeze estimator gives the same quantity at much lower cost.

### Cited Findings
- The law of total variance underlies the closed index S_u = Var(E[Y|X_u])/Var(Y) and the hierarchical model/scenario/parameter decomposition used by Dai & Ye (2015), where mean and variance terms are estimated (there via sparse-grid collocation instead of brute-force nested loops) — [Dai & Ye 2015 PDF](https://people.sc.fsu.edu/~mye/pdf/paper51.pdf) **[verified]**.
- Stochastic computer models: when one input is an uncontrollable random seed/field, Iooss, Ribatet & Marrel model E[Y|X] and Var(Y|X) jointly (mean and dispersion metamodels); total sensitivity of the seed group is obtained from the dispersion component — [arXiv 0802.0443](https://arxiv.org/pdf/0802.0443); published as Marrel et al. (2012) Stat. Comput. 22:833-847, [doi:10.1007/s11222-011-9274-8](https://www.doi.org/10.1007/S11222-011-9274-8) **[verified]**.

### Inferences (standard results)
- Estimator: for i = 1..N_S draw structure s_i; for j = 1..N_P draw physics p_ij; ȳ_i = mean_j Y(s_i, p_ij), v_i = within-sample variance. Then
  - E[Var(Y|S)] ≈ (1/N_S) Σ v_i (unbiased),
  - Var(E[Y|S]) ≈ Var_i(ȳ_i) - (1/N_P)·mean_i(v_i) (bias correction: raw Var_i(ȳ_i) overestimates by E[Var(Y|S)]/N_P).
  - Structural fraction ≈ Var(E[Y|S]) / [Var(E[Y|S]) + E[Var(Y|S)]].
- Cost/accuracy: the precision of the between-structure variance is dominated by N_S (it is a variance estimate from N_S group means; relative SE ≈ sqrt(2/(N_S-1)) for Gaussian group means). N_P can be small (even N_P = 2 is an unbiased one-way ANOVA design; that is exactly what the pick-freeze pair with "same structure, different physics" does). Practical: N_S = 100-200, N_P = 2-10 (200-2,000 runs) is more efficient than, e.g., 50 x 50 = 2,500.
- Practical advantage for WBGeo: the outer loop (structural model + mesh) is computed once per s_i and reused for N_P simulations, so meshing cost scales with N_S only. This is the main argument for a nested/ANOVA layout over a fully crossed Saltelli design if structural modelling + meshing dominates cost.
- Caveat: nested MC only separates two groups cleanly in the order chosen (S outer). If structure-physics interaction exists, it is attributed to the inner (E[Var(Y|S)]) term; the grouped Sobol T_S - S_S quantifies it explicitly.

### Gaps
- No single source found giving a recommended N_S/N_P ratio for geoscience chains; numbers above are inferences from standard one-way random-effects ANOVA theory.

---

## 3. Moment-independent measures (delta, PAWN) and screening (Morris)

### Takeaway
Use Morris (cost r(k+1), r ≈ 10-50) for screening many scalar inputs before an expensive Sobol study; use PAWN/delta when the quantity of interest is skewed, multimodal or about tails (exceedance of a temperature threshold), but be aware PAWN's tuning makes rankings less robust than Sobol total indices.

### Cited Findings
- PAWN (Pianosi & Wagener 2015, Environ. Model. Softw.): density-based indices computed from output CDFs (Kolmogorov-Smirnov distance between unconditional and conditional CDFs), suitable for highly skewed or multimodal output and can be tailored to output sub-ranges such as extremes — [BL record](https://eld.bl.uk/catalog/100054962133_0x000001); [AGU 2014 abstract](https://agu.confex.com/agu/fm14/preliminaryview.cgi/Paper16419.html) **[verified]**. DOI 10.1016/j.envsoft.2015.01.004 **[bibliographic, not re-verified]**.
- Pianosi & Wagener (2018, Environ. Model. Softw.) give a "generic input-output sample" PAWN approximation with one tuning parameter instead of three — [BL record](https://eld.bl.uk/catalog/100138187214_0x000001) **[verified]**. Implication: PAWN can be computed post hoc from any existing (e.g. LHS) ensemble.
- Puy, Lo Piano & Saltelli (2020, Environ. Model. Softw.): design uncertainties in PAWN create non-negligible chances of biased ranking/screening, unlike the Sobol total-order index — [arXiv 1904.04488](https://arxiv.org/abs/1904.04488) **[verified]**.
- Borgonovo (2007) delta: δ_i = ½ E_{X_i}[ ∫ |f_Y(y) - f_{Y|X_i}(y)| dy ], a moment-independent importance measure; Reliab. Eng. Syst. Saf. 92(6):771-784, [doi:10.1016/j.ress.2006.04.015](https://doi.org/10.1016/j.ress.2006.04.015) **[bibliographic, not re-verified; search did not return it]**.
- Morris elementary effects: EE_i = [f(x + Δe_i) - f(x)]/Δ along r one-at-a-time trajectories, cost r(k+1); μ* (mean |EE|) and σ; Morris (1991) Technometrics 33:161-174, [doi:10.1080/00401706.1991.10484804](https://doi.org/10.1080/00401706.1991.10484804); Campolongo, Cariboni & Saltelli (2007) Environ. Model. Softw. 22:1509-1518 (μ*, improved trajectories, groups of factors), [doi:10.1016/j.envsoft.2006.10.004](https://doi.org/10.1016/j.envsoft.2006.10.004) **[bibliographic, not re-verified]**.
- Herman et al. (2013) compare Sobol and Morris on a spatially distributed watershed model (Morris gives similar screening at a fraction of the cost) — [HESS 17:2893](https://hess.copernicus.org/articles/17/2893/2013/hess-17-2893-2013.pdf) **[verified for the comparison; "similar screening" from bibliographic knowledge]**.
- Morris and ANOVA factorial designs have been extended to treat a soil pattern (spatial map) as an explicit input factor — [Lagacherie et al.-type agro-hydrology study, HAL thesis](https://hal.inrae.fr/tel-00761032v1/document) **[verified as described in search summary]**.
- Reviews: Pianosi et al. (2016) "Sensitivity analysis of environmental models: A systematic review with practical workflow", Environ. Model. Softw. 79:214-232, [doi:10.1016/j.envsoft.2016.02.008](https://doi.org/10.1016/j.envsoft.2016.02.008); Iooss & Lemaître (2015) "A review on global sensitivity analysis methods", in Uncertainty Management in Simulation-Optimization of Complex Systems, Springer, [doi:10.1007/978-1-4899-7547-8_5](https://doi.org/10.1007/978-1-4899-7547-8_5), [arXiv 1404.2405](https://arxiv.org/abs/1404.2405) **[bibliographic, not re-verified]**; Razavi et al. (2021) "The Future of Sensitivity Analysis", Environ. Model. Softw. 137:104954, [doi:10.1016/j.envsoft.2020.104954](https://doi.org/10.1016/j.envsoft.2020.104954), open access ([Birmingham PDF](https://research.birmingham.ac.uk/files/177149087/1_s2.0_S1364815220310112_main.pdf)) — names computational burden of SA as a key research challenge **[verified]**.

### Inferences
- Morris needs an ordered, continuous-ish factor; for the structural realization index ξ it is meaningless (adjacent indices are unrelated). Use Morris inside a group (e.g. among 10-30 physical parameters, or among structural perturbation magnitudes) or use grouped Morris (Campolongo 2007).
- For WBGeo QoIs like "probability that T > threshold at depth z" or P10/P90 of produced temperature, PAWN/delta on the same ensemble complement Sobol (which only explains variance).

### Gaps
- Did not retrieve the Borgonovo 2007 paper or PAWN's recommended sample sizes directly.

---

## 4. Sampling designs, convergence, and run counts for statistics and indices

### Takeaway
Plain MC error decays as N^(-1/2) regardless of dimension; LHS and scrambled Sobol QMC improve this for smooth, low-effective-dimension outputs (scrambled nets up to ~N^(-3/2) for very smooth integrands), and Sobol sequences should be used with N a power of 2. Run-count rules: mean/std ~100-200 runs, P10/P90 ~ a few hundred, 95/95 upper bound 59 runs (Wilks), small exceedance probabilities N ≈ 100(1-p)/p for 10% CV, Sobol indices N = 500-2000 per base matrix x (k+2) — and always check convergence by bootstrap, since fixed rules are case-dependent.

### Cited Findings
- Sarrazin, Pianosi & Wagener (2016) "Global Sensitivity Analysis of environmental models: Convergence and validation", Environ. Model. Softw. 79:135-152, [doi:10.1016/j.envsoft.2016.02.005](https://doi.org/10.1016/j.envsoft.2016.02.005): bootstrap-based convergence criteria for screening, ranking and index values (RSA, Morris, Sobol on three hydrological models); screening and ranking converge before index values; convergence is case-dependent, so "fit-for-all" sample-size rules should not be used — [CORE](https://core.ac.uk/download/33131811.pdf); [BL record](https://eld.bl.uk/catalog/100069766479_0x000001) **[verified]**.
- Wilks: one-sided first-order 95%/95% tolerance limit needs n = 59 (the maximum of 59 runs exceeds the 95th percentile with 95% confidence), from 1 - γ^n ≥ β; second/higher-order statistics reduce over-prediction but need more runs (4th-order 95/95: 153 runs) — [Dakota docs](https://snl-dakota.github.io/docs/6.18.0/users/usingdakota/reference/method-sampling-wilks.html); [OpenTURNS theory](https://openturns.github.io/openturns/1.21/theory/data_analysis/quantile_estimation_wilks.html); [INL/OSTI report](https://www.osti.gov/servlets/purl/1462375) **[verified]**. Critique: the 59-run maximum is a high-variance estimator — [arXiv physics/0308086](https://arxiv.org/pdf/physics/0308086) **[verified]**.
- Janon, Klein, Lagnoux, Nodet & Prieur (2014) "Asymptotic normality and efficiency of two Sobol index estimators", ESAIM: P&S 18:342-364, [doi:10.1051/ps/2013040](https://doi.org/10.1051/ps/2013040): CLT for pick-freeze estimators, enabling asymptotic confidence intervals **[bibliographic, not re-verified]**.
- Owen (1997) "Scrambled net variance for integrals of smooth functions", Ann. Statist. 25:1541-1562, [doi:10.1214/aos/1069362747](https://doi.org/10.1214/aos/1069362747): scrambled (t,m,s)-nets attain RMSE O(N^(-3/2)(log N)^((s-1)/2)) for smooth integrands; unscrambled QMC is O((log N)^s / N) (Koksma-Hlawka) **[bibliographic, not re-verified]**.

### Inferences (standard statistical results; formulas)
- **Mean:** SE(ȳ) = σ/√N. For SE = 10% of σ: N = 100.
- **Standard deviation:** relative SE(s) ≈ 1/√(2(N-1)) for near-Gaussian Y: N = 50 → 10%, N = 200 → 5%. Heavier tails need more.
- **Quantile q_p (P10/P90):** SE(q̂_p) ≈ √(p(1-p)/N) / f_Y(q_p). Distribution-free CI from order statistics (binomial). For P10/P90 with a usable CI, N ≈ 200-500 is typical; P1/P99 needs thousands.
- **Exceedance probability p:** CV(p̂) = √((1-p)/(N p)) → for CV = 10%: N ≈ 100(1-p)/p; p = 0.1 → 900, p = 0.01 → 9,900. Hence rare events need importance sampling, subset simulation or surrogates.
- **Sobol indices:** Saltelli-type designs with N = 2^9-2^11 (512-2,048) base samples are commonly used (SALib requires N a power of 2 for its Saltelli/Sobol sampler); total cost N(k+2) or N(G+2) for groups. Small first-order indices are the hardest to estimate (absolute SE ~ 1/√N, roughly independent of the index value), so a group with S ≈ 0.05 is indistinguishable from 0 at N ≈ 500 unless bootstrap CIs are checked.
- **Bootstrap/convergence monitoring:** resample rows of (A, B, A_B) jointly, recompute indices B = 500-1000 times; plot index and CI width vs. N (doubling N with nested Sobol sequences, which is natural because Sobol points are extensible). Stop when CI width < chosen tolerance (e.g. 0.05) and ranking is stable — follows Sarrazin et al. 2016.
- **Design choice for WBGeo ensemble runner:**
  - Scrambled Sobol QMC (scipy.stats.qmc.Sobol, scramble=True, N = 2^m) for continuous structural perturbations and physical parameters; supports sequential extension (add 2^m more points) and randomization replicates for error estimates.
  - LHS for one-shot UQ ensembles (mean/std/percentiles) when N is fixed and not a power of 2; maximin/optimized LHS for surrogate training.
  - Plain MC (random seeds) for discrete realization indices and when ensemble members may fail (failed runs break QMC balance less badly when removed from MC).
  - The structural index ξ can be generated from one QMC coordinate via floor(u·M).

### Gaps
- No authoritative source found stating a universal "N for Sobol indices" (Sarrazin et al. explicitly argue against one); numbers above are common practice, not a sourced rule.
- Failure handling (non-converging meshes / simulations) in QMC/Sobol designs: no source retrieved.

---

## 5. Surrogates and multilevel/multifidelity methods

### Takeaway
PCE gives all Sobol indices (including grouped) analytically from coefficients after a few hundred training runs, if the output is smooth in continuous inputs; GP emulators give indices with uncertainty; reduced-basis methods (Degen & Wellmann) make full-field geothermal GSA feasible; MLMC/multifidelity combine many cheap coarse-mesh runs with few fine ones. Discrete structural realizations break smooth surrogates, so surrogates are most useful for the physics group conditional on a structure, or when the structure is parametrized by a few continuous parameters.

### Cited Findings
- Sudret (2008) "Global sensitivity analysis using polynomial chaos expansions", Reliab. Eng. Syst. Saf. 93(7):964-979: PCE surrogate whose Sobol indices are computed analytically as post-processing of coefficients — [EconPapers](https://econpapers.repec.org/RePEc:eee:reensy:v:93:y:2008:i:7:p:964-979) **[verified]**; DOI [10.1016/j.ress.2007.04.002](https://doi.org/10.1016/j.ress.2007.04.002) **[not verified in search]**. Formulas (standard, from Sudret 2008): Y ≈ Σ_α c_α Ψ_α(X), orthonormal basis; Var(Y) = Σ_{α≠0} c_α^2; S_u = Σ_{α ∈ A_u} c_α^2 / Var(Y) where A_u = multi-indices with nonzero entries exactly in u; T_i = Σ_{α: α_i>0} c_α^2 / Var(Y). Grouped index for group G: sum over α whose nonzero entries lie only in G (closed) or touch G (total).
- Le Gratiet, Marelli & Sudret (2016) "Metamodel-based sensitivity analysis: polynomial chaos expansions and Gaussian processes" (Handbook of UQ) review PCE- and GP-based Sobol estimation — [arXiv 1606.04273](https://arxiv.org/pdf/1606.04273) **[verified]**; sparse/efficient PCE designs — [arXiv 1705.03944](https://arxiv.org/pdf/1705.03944) **[verified]**.
- Marrel et al. (2012): GP-based joint metamodels for stochastic codes (mean + dispersion) give accurate indices even with heteroscedasticity — [HAL](https://hal.archives-ouvertes.fr/hal-00525489) **[verified]**.
- Degen et al. use reduced-basis (RB) surrogates for geothermal models: Scientific Reports (2022) — RB full-state predictions fast enough for probabilistic work, 2D/3D predictive uncertainty maps, SALib for SA and PyMC for UQ — [Sci Rep PDF](https://www.nature.com/articles/s41598-022-08017-2.pdf); [ESSOAr preprint](https://doi.org/10.1002/essoar.10504276.2) **[verified]**. Degen, Veroy, Freymark, Scheck-Wenderoth, Poulet & Wellmann (2021) Geothermics, Upper Rhine Graben: local SA overestimates some parameters, global SA is needed for robust calibration — [GMD-related record / search summary](https://gmd.copernicus.org/articles/14/1699/2021/gmd-14-1699-2021.html) **[verified via search summary; exact venue for the URL is a GMD paper by Degen et al. 2021 — check]**.
- Degen, Cacace, Moulaeifard & Wellmann (EGU22): uncertainties come from rock properties and structural geometry; NURBS/subdivision-surface geometry parametrization proposed to include structural uncertainty in the RB/SA workflow — [EGU22-6919](https://meetingorganizer.copernicus.org/EGU22/EGU22-6919.html) **[verified]**. A 2026 Degen & Wellmann guideline on SA method choice for subsurface simulations exists (Fraunhofer IEG record) but was not accessible (bot protection) — [publica.fraunhofer.de](https://publica.fraunhofer.de/handle/publica/514002).
- Giles (2015) "Multilevel Monte Carlo methods", Acta Numerica 24:259-328 — [Cambridge PDF](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/C5AF9A57ED8FF8FDF08074C1071C5511/S096249291500001Xa.pdf/div-class-title-multilevel-monte-carlo-methods-div.pdf); [codes](https://people.maths.ox.ac.uk/gilesm/acta) **[verified]**; DOI 10.1017/S096249291500001X (inferred from URL). Core formulas (standard, Giles 2015): E[P_L] = E[P_0] + Σ_{l=1}^L E[P_l - P_{l-1}]; optimal N_l ∝ √(V_l/C_l); total cost for RMSE ε is O(ε^-2) when variance decay beats cost growth (vs. O(ε^(-2-γ/α)) for standard MC).
- Peherstorfer, Willcox & Gunzburger (2018) "Survey of multifidelity methods in uncertainty propagation, inference, and optimization", SIAM Review 60(3):550-591, [doi:10.1137/16M1082469](https://doi.org/10.1137/16M1082469): strategies adaptation, fusion, filtering; low-fidelity models give speed while the high-fidelity model stays in the loop for accuracy guarantees — [NYU PDF](https://cims.nyu.edu/~pehersto/preprints/multi-fidelity-survey-peherstorfer-willcox-gunzburger.pdf) **[verified]**.

### Inferences
- **WBGeo levels for MLMC/multifidelity:** natural fidelity hierarchy = mesh resolution (structured coarse/fine, octree refinement levels) and physics (conduction-only vs. coupled hydrothermal). Coupling across levels requires the same structural realization and physical parameters on both levels (same seed) — feasible because the runner already controls seeds.
- **Surrogate strategy for the attribution question:** (a) group-level Sobol by direct MC/QMC with caching of structure+mesh; or (b) for each of N_S structures train a cheap PCE/RB surrogate in physical parameters, then compute E[Y|S] and Var(Y|S) analytically per structure and combine via law of total variance — a "surrogate-in-the-inner-loop" nested design. (b) is attractive when the simulation is cheap relative to meshing or when N_P must be large.
- PCE training-set rule of thumb (common practice, not sourced here): oversampling 2-3x the number of basis terms for least-squares PCE; sparse (LARS) PCE reduces this.

### Gaps
- Could not retrieve the 2026 Degen & Wellmann SA guideline (access denied).
- No source found for MLMC applied specifically to sensitivity indices in structural-geology chains (MLMC for Sobol indices exists in the literature, but not retrieved this session).

---

## 6. Spatial / field outputs: per-cell Sobol maps, PCA/KL reduction

### Takeaway
For field outputs (temperature/pressure on a mesh), either compute per-cell (site) Sobol maps from the same pick-freeze ensemble at no extra model cost, or compute aggregated/generalized Sobol indices (variance-weighted over cells), or reduce the output with PCA/KL first and compute indices of the leading components. Changing structural geometry changes meshes, so outputs must first be interpolated to a common evaluation grid.

### Cited Findings
- Gamboa, Janon, Klein & Lagnoux (2014) "Sensitivity analysis for multidimensional and functional outputs", Electron. J. Statist. 8:575-603: generalized Sobol indices for vector/functional (Hilbert-space) outputs, S_u = trace(C_u)/trace(Σ) (per bibliographic knowledge), invariant under isometry and scaling, estimable by pick-freeze with asymptotic results; implicitly considered by Lamboni et al. — [Project Euclid](https://projecteuclid.org/euclid.ejs/1400592265); [arXiv 1303.3574](https://arxiv.org/pdf/1303.3574) **[verified; trace formula from bibliographic knowledge]**.
- Lamboni, Monod & Makowski (2011) "Multivariate sensitivity analysis to measure global contribution of input factors in dynamic models", Reliab. Eng. Syst. Saf. 96:450-459 — PCA of outputs then Sobol indices of principal components, aggregated as generalized indices weighted by explained variance; [doi:10.1016/j.ress.2010.12.002](https://doi.org/10.1016/j.ress.2010.12.002) **[bibliographic, not re-verified]**.
- Marrel, Iooss, Jullien, Laurent & Volkova (2011) "Global sensitivity analysis for models with spatially dependent outputs", Environmetrics: per-location Sobol maps using a functional metamodel (wavelet/PCA-reduced GP) — [arXiv 0911.1189](https://arxiv.org/pdf/0911.1189) **[verified]**.
- Lilburne & Tarantola (2009): indices can be computed against the spatial average output or per location — [CORE](https://core.ac.uk/download/52630826.pdf) **[verified]**.
- Degen et al. (2022, Sci Rep) produce 2D/3D predictive uncertainty maps for geothermal models via RB surrogates — [Sci Rep](https://www.nature.com/articles/s41598-022-08017-2.pdf) **[verified]**.

### Inferences
- Per-cell Sobol maps (structural share map vs. physical share map) are the most intuitive product for geoscientists: "where does geometry dominate, where do rock properties dominate?" They cost nothing extra in runs but need more N for stable per-cell indices in low-variance cells (mask cells where Var(Y) is tiny).
- Aggregated (generalized) index = Σ_cells Var(E[Y_c|X_u]) / Σ_cells Var(Y_c) gives one number per group for the whole field — the variance-weighted average of per-cell indices.
- For WBGeo: because each structural realization yields a different mesh, map results to a fixed evaluation grid (e.g. the RegularGrid of the structural model, or probe points/wells) before computing statistics. Interpolation error then enters the structural group's apparent contribution; keep it small relative to Var(Y).

### Gaps
- No retrieved source on best practice for sensitivity analysis when the mesh itself changes between realizations (mesh-to-common-grid mapping effects).
