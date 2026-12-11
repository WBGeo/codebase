# Python UQ / sensitivity-analysis libraries, MOOSE Stochastic Tools and ensemble execution for WBGeo

Research date: 2026-12-11. Version/date/licence data were pulled live from the PyPI JSON API (`https://pypi.org/pypi/<name>/json`) and the GitHub REST API (`gh api repos/<owner>/<repo>`) on that day unless stated otherwise. Feature statements marked "(not verified this session)" come from prior knowledge and should be checked before relying on them.

**WBGeo context that drives the recommendations** (from the local checkout):
- WBGeo is licensed **EUPL-1.2** (`LICENSE`, `pyproject.toml` classifier "European Union Public Licence 1.2 (EUPL 1.2)").
- `requirements.txt` pins **numpy==1.26.4**, scipy==1.17.1, pandas==2.2.2, scikit-learn~=1.5.2, matplotlib==3.8.4, torch==2.5.1+cpu, netCDF4==1.7.2. Several current UQ releases require NumPy >= 2 (see table), so the NumPy 2 migration is a gating factor.
- GOLEM runs from the Docker image `registry.git.rwth-aachen.de/wbgeo/container-registry/golem:latest` (`docker-compose.yml` line 92); the MOOSE version inside the image was not checked.
- SALib 1.5.1 has been used on NumPy 1.26 in related sensitivity work in the project; SALib's `delta` method needed an `np.trapezoid` shim on NumPy 1.26 (internal observation, not re-verified).

---

## Comparison table and per-candidate notes

### Takeaway
Only a handful of candidates are simultaneously permissively licensed, actively released in 2026, pip-installable with light dependencies and Python 3.12-ready: **scipy.stats.qmc** (already a dependency), **SALib**, **OpenTURNS** (LGPL, heavier but complete), **SMT**, **emukit/GPy**, **UM-Bridge**, **emcee**. chaospy is stale (no release since 2025-08), UQpy and EasyVVUQ pin old stacks that conflict with WBGeo's pins, Uncertainpy is abandoned, and QUEENS/Dakota/MUQ are not plain-pip dependencies.

### Comparison table (verified metadata)

| Package | Latest version (date) | Licence (precise) | Python req. | Install | Core runtime deps (non-extra) | Maintenance signal |
|---|---|---|---|---|---|---|
| scipy (`scipy.stats`, `scipy.stats.qmc`) | 1.18.1 (2026-08-21) | BSD-3-Clause | >=3.12 | pip, conda | numpy>=2.0,<2.8 | very active |
| SALib | 1.6.0 (2026-09-19, PyPI) | MIT | >=3.10 | pip, conda-forge (n.v.) | matplotlib>=3.5, multiprocess, numpy>=2.0, pandas>=2.0, scipy>=1.9.3 | active (push 2026-12-06) |
| chaospy | 4.3.21 (2025-08-29) | MIT | >=3.9 | pip | numpy>=1.20, numpoly>=1.2.12, scipy, setuptools | last commit 2025-08-29 ("locking openturns") |
| numpoly (chaospy backend) | 1.3.9 (2026-01-02) | BSD-2-Clause | >=3.9 | pip | numpy>=2.0 | - |
| OpenTURNS | 1.28 (2026-11-19) | LGPL-3.0-or-later (+ extra licences for bundled parts, `COPYING.*`) | wheels tagged cp39 (likely abi3) | pip wheels, conda-forge (n.v.) | dill, psutil | very active (push 2026-12-11) |
| UQpy | 4.2.1 (2025-08-19) | MIT | >3.9 | pip | **numpy==1.26.4, matplotlib==3.8.4, scikit-learn==1.4.2, torch~=2.2.2**, beartype==0.18.5, fire, torchinfo | repo push 2026-12-01, no release since 2025-08 |
| PyApprox | 2.0.0 (2026-06-07) | MIT | >=3.11 | pip | numpy>=2.0, scipy>=1.11, sympy, networkx, **torch>=2.0**, matplotlib | active (push 2026-12-06) |
| emukit | 0.5.1 (2026-02-22) | Apache-2.0 | >=3.10 | pip | numpy, scipy, matplotlib>=3.9, emcee | active (push 2026-12-08) |
| GPy (emukit's usual GP backend) | 1.15.0 (2026-10-24) | BSD-3-Clause | >=3.9,<4 (wheels cp311-cp314) | pip | numpy>=2, paramz, scipy, six | active |
| SMT (Surrogate Modeling Toolbox) | v2.15.1 (2026-11-04, GitHub release) | BSD-3-Clause | n.v. | pip `smt` (PyPI query failed this session) | n.v. | active (push 2026-11-29) |
| UM-Bridge | 1.2.10 (2026-09-23, PyPI) | MIT | not declared | pip | aiohttp, requests, asyncio, numpy | active (push 2026-12-10); GitHub "latest release" object stale (v1.2.2, 2023) |
| EasyVVUQ (VECMA) | 1.3 (2025-07-15) | "LGPL-3.0 AND GPL-3.0" (PyPI); repo LGPL-3.0 | >=3.8 | pip | **numpy<2, chaospy==4.3.2, numpoly==1.1.3**, SALib, SQLAlchemy, cerberus, **dask[complete], dask_jobqueue**, scikit-learn, jinja2 | push 2026-11-06 |
| QCG-PilotJob (VECMA) | 0.14.2 (2025-04-08) | Apache-2.0 | not declared | pip | pyzmq, click, psutil | repo moved to `psnc-qcg/QCG-PilotJob`, last push 2025-04-08 |
| QUEENS | no tagged release; commit 2026-12-08 | LGPL-3.0-or-later | >=3.12, Unix only | **source only** (`pip install .`), not on PyPI | n.v. | active |
| Dakota (+ Python API) | 7.0.0 (2026-11-17) | GNU LGPL (LICENSE file; third-party parts under compatible licences) | compiled Python modules built for **Python 3.13 only** | binary/source packages; **not on PyPI** (PyPI `dakota` 0.0.1 from 2013 is unrelated) | C++ stack (Boost, Trilinos optional) | very active |
| MUQ (MIT UQ library) | n.v. | n.v. | n.v. | conda-forge / source (n.v.) | C++ | PyPI name `muq` 0.1.0 is an **unrelated** Tencent project |
| Uncertainpy | 1.2.3 (2020-11-02) | GPL-3.0 | >=3 | pip | - | last push 2022-09-28: effectively unmaintained |
| UQLab | MATLAB only | proprietary-free academic licence (n.v.) | - | - | MATLAB | note only, not usable from Python |
| qmcpy | 2.4 (2026-08-25) | Apache-2.0 | >=3.5 (wheel cp313 only) | pip | numpy, scipy, qmctoolscl | active |
| pyDOE3 | 1.6.2 (2026-01-12) | BSD-3-Clause | classifiers up to 3.12 | pip | numpy, scipy | active |
| uqtestfuns | 0.7.0 (2026-10-06) | MIT | >=3.10 | pip | numpy, scipy, pyyaml, tabulate | test-function catalogue |
| emcee | 3.1.6 (2024-04-19) | MIT | not declared | pip, conda | numpy | stable/low churn (push 2026-12-07) |
| PyMC | v6.4.0 (2026-11-01, GitHub) | GitHub reports NOASSERTION (project is Apache-2.0 per its LICENSE, n.v. this session) | n.v. | pip/conda (PyPI query failed) | pytensor 3.4.1 (py >=3.12,<3.16, numba), arviz 1.3.0 (py>=3.12) | very active |
| NumPyro | 0.22.0 (2026-09-18) | Apache-2.0 | >=3.11 | pip | jax, jaxlib>=0.7 | active |
| Pyro | 1.9.2 (2026-10-03) | Apache-2.0 | >=3.8 | pip | torch>=2.0 | active |
| GPyTorch / BoTorch | 1.15.2 (2026-02-28) / 0.18.1 (2026-06-08) | MIT / MIT | >=3.10 / >=3.11 | pip | torch | active |
| MOOSE Stochastic Tools | part of MOOSE (no versioned releases; master push 2026-12-11) | LGPL-2.1 | - | compiled into a MOOSE app | C++ MOOSE | very active |
| GOLEM | v1.0 (2017-09-29); last commit 2024-05-09 | GPL-3.0 | - | compile against MOOSE | MOOSE | low activity |

(n.v. = not verified in this session.)

### Cited Findings
- SALib 1.6.0, uploaded 2026-09-19, MIT, requires Python >=3.10 and numpy>=2.0, pandas>=2.0, scipy>=1.9.3, matplotlib>=3.5, multiprocess — [PyPI SALib](https://pypi.org/project/SALib/). The GitHub "latest release" object is still v1.5.2 (2025-10-12), so PyPI is ahead of GitHub releases — [GitHub SALib](https://github.com/SALib/SALib).
- SALib analysis methods in `src/SALib/analyze`: delta (moment-independent), dgsm, discrepancy, enhanced_hdmr, fast (eFAST), ff (fractional factorial), hdmr, morris, pawn, radial_ee, rbd_fast, rsa (regional SA), shapley, sobol, sobol_jansen; samplers: directions, fast_sampler, ff, finite_diff, latin (LHS), morris, radial, saltelli, shapley, sobol, sobol_sequence — [GitHub SALib source tree](https://github.com/SALib/SALib/tree/main/src/SALib).
- chaospy 4.3.21 (2025-08-29), MIT, deps numpy, numpoly, scipy, setuptools — [PyPI chaospy](https://pypi.org/project/chaospy/); last three commits all on 2025-08-29 ("locking openturns", "remove debug statement", "bump"), i.e. no development for ~15 months — [GitHub chaospy](https://github.com/jonathf/chaospy).
- OpenTURNS 1.28 released 2026-11-19 on PyPI, LGPLv3+, runtime deps dill and psutil — [PyPI openturns](https://pypi.org/project/openturns/). README: "OpenTURNS is a scientific C++ and Python library featuring an internal data model and algorithms dedicated to the treatment of uncertainties ... distributed under the GNU Lesser General Public License version 3 or, at your option, any later version ... Additional licenses apply to some parts of the library" — [GitHub openturns](https://github.com/openturns/openturns).
- UQpy 4.2.1 (2025-08-19), MIT, hard pins numpy==1.26.4, matplotlib==3.8.4, scikit-learn==1.4.2, torch~=2.2.2, beartype==0.18.5 — [PyPI UQpy](https://pypi.org/project/UQpy/).
- PyApprox 2.0.0 (2026-06-07), MIT, Python >=3.11, deps numpy>=2.0, torch>=2.0, sympy, networkx — [PyPI pyapprox](https://pypi.org/project/pyapprox/).
- emukit 0.5.1 (2026-02-22), Apache-2.0, deps numpy, scipy, matplotlib>=3.9, emcee — [PyPI emukit](https://pypi.org/project/emukit/); GPy 1.15.0 (2026-10-24), BSD-3-Clause, wheels for cp311-cp314 — [PyPI GPy](https://pypi.org/project/GPy/).
- SMT latest GitHub release v2.15.1 published 2026-11-04, BSD-3-Clause — [GitHub SMTorg/smt](https://github.com/SMTorg/smt).
- UM-Bridge: "a unified interface for numerical models that is accessible from virtually any programming language or framework. It is primarily intended for coupling advanced models (e.g. simulations of complex physical processes) to advanced statistical or optimization methods"; PyPI 1.2.10 (2026-09-23), MIT, deps aiohttp, requests, numpy — [GitHub UM-Bridge](https://github.com/UM-Bridge/umbridge), [PyPI umbridge](https://pypi.org/project/umbridge/).
- EasyVVUQ 1.3 (2025-07-15), licence metadata "LGPL-3.0 AND GPL-3.0", deps numpy<2, chaospy==4.3.2, numpoly==1.1.3, SALib, SQLAlchemy, dask[complete], dask_jobqueue — [PyPI easyvvuq](https://pypi.org/project/easyvvuq/).
- QCG-PilotJob 0.14.2 (2025-04-08), Apache-2.0, repo now `psnc-qcg/QCG-PilotJob`, last push 2025-04-08 — [PyPI qcg-pilotjob](https://pypi.org/project/qcg-pilotjob/), [GitHub](https://github.com/psnc-qcg/QCG-PilotJob).
- QUEENS: "a Python framework for solver-independent multi-query analyses of large-scale computational models" offering parameter studies, sensitivity analysis, surrogate modeling, UQ, Bayesian inverse analysis, "parallel queries of large-scale computational models", "smooth scaling from laptop to HPC cluster"; prerequisites "A Unix system with Python 3.12 or newer"; install via `pip install .` from a checkout; licence LGPL-3.0-or-later; last commit 2026-12-08; no tags — [GitHub queens-py/queens](https://github.com/queens-py/queens).
- Dakota 7.0.0 released 2026-11-17 — [GitHub snl-dakota/dakota releases](https://github.com/snl-dakota/dakota/releases). "Dakota 7.0 adds a Python API ... Study components — methods, models, variables, interfaces — are ordinary Python or C++ objects"; "Python bindings are provided for nearly all iterators and models"; "Dakota's compiled Python modules were built using Python 3.13, and compatible only with this Major.minor version"; PyPI availability is planned for a future release; "GUI packages are not yet available" — [Dakota 7.0 release notes](https://snl-dakota.github.io/docs/7.0.0/users/misc/releasenotes/70.html). LICENSE: "Dakota is distributed under the GNU Lesser General Public License" — [GitHub snl-dakota/dakota](https://github.com/snl-dakota/dakota).
- PyPI `dakota` is version 0.0.1 from 2013 (CC BY-SA licence) and PyPI `muq` 0.1.0 points to `tencent-ailab/MuQ`: both are unrelated to the UQ tools — [PyPI dakota](https://pypi.org/project/dakota/), [PyPI muq](https://pypi.org/project/muq/).
- Uncertainpy 1.2.3 (2020-11-02), GPL-3.0, last repo push 2022-09-28 — [GitHub simetenn/uncertainpy](https://github.com/simetenn/uncertainpy).
- scipy 1.18.1 (2026-08-21), BSD, Python >=3.12, numpy>=2.0.0,<2.8 — [PyPI scipy](https://pypi.org/project/scipy/).
- qmcpy 2.4 (2026-08-25), Apache — [PyPI qmcpy](https://pypi.org/project/qmcpy/); pyDOE3 1.6.2 (2026-01-12), BSD-3-Clause — [PyPI pyDOE3](https://pypi.org/project/pyDOE3/); uqtestfuns 0.7.0 (2026-10-06), MIT — [PyPI uqtestfuns](https://pypi.org/project/uqtestfuns/).
- emcee 3.1.6 (2024-04-19), MIT, only dep numpy — [PyPI emcee](https://pypi.org/project/emcee/); PyMC v6.4.0 (2026-11-01) — [GitHub pymc](https://github.com/pymc-devs/pymc/releases); pytensor 3.4.1 (2026-12-04, Python >=3.12,<3.16, needs numba) — [PyPI pytensor](https://pypi.org/project/pytensor/); arviz 1.3.0 (2026-08-11, Python >=3.12) — [PyPI arviz](https://pypi.org/project/arviz/); numpyro 0.22.0 (2026-09-18, Apache, jax>=0.7) — [PyPI numpyro](https://pypi.org/project/numpyro/).

### Inferences
- **NumPy 2 is the blocker, not the libraries.** SALib 1.6, scipy 1.18, PyApprox 2.0, GPy 1.15, numpoly 1.3.9 all require NumPy >= 2, while WBGeo pins numpy==1.26.4. Until WBGeo moves to NumPy 2, SALib must be pinned to 1.5.x (as used in related project work). UQpy goes the other way: it hard-pins numpy==1.26.4 *and* torch~=2.2.2 / scikit-learn==1.4.2, which conflicts with WBGeo's torch 2.5.1 and scikit-learn 1.5.2 now and with any NumPy 2 future. UQpy is therefore not adoptable as a dependency.
- EasyVVUQ pins numpy<2 and a 2021-era chaospy==4.3.2 plus the full Dask stack; it is too heavy and too pinned for a core dependency.
- chaospy is functionally rich for PCE but its maintenance has stopped since 2025-08; OpenTURNS or PyApprox are the maintained PCE alternatives.
- Licence fit for an EUPL-1.2 project: MIT/BSD/Apache dependencies are unproblematic. LGPL dependencies (OpenTURNS, QUEENS, Dakota, MOOSE, EasyVVUQ's LGPL part) used as separately installed Python packages/executables should be fine. GPL-3.0 components (Uncertainpy, GOLEM, the GPL-3.0 part of EasyVVUQ) would impose GPL terms on a combined distributed work; GOLEM is already run as a separate Docker executable, which keeps it at arm's length. (Not legal advice; EUPL-1.2's compatibility appendix lists GPLv2/v3, LGPL, MPL etc., but I did not fetch it this session.)

### Gaps
- SMT and PyMC PyPI metadata (Python requirement, deps) could not be fetched (PyPI JSON request failed for these two names); only GitHub release data is verified.
- MUQ licence, latest version and conda-forge status were not verified.
- Persalys (OpenTURNS GUI): `github.com/openturns/persalys` returned 404; its current hosting, licence and release were not verified.
- UQLab licensing terms were not checked (MATLAB only, mention only).
- conda-forge availability was not checked per package.

---

## Feature coverage per candidate (distributions, correlations, designs, indices, surrogates, MLMC, Bayesian, API, parallelism)

### Takeaway
For WBGeo's three needs, scipy.stats(+qmc) covers distributions and sampling designs, SALib covers sensitivity indices (broadest method set, numpy-array API, no own distribution/correlation model), and surrogates are best kept optional (OpenTURNS for PCE + kriging + copulas in one LGPL package; SMT/emukit/GPy or scikit-learn GPs for permissive options). MLMC and Bayesian calibration are later steps (PyApprox / UM-Bridge / emcee / PyMC).

### Cited Findings
- SALib method set (see list above) includes variance-based (Sobol, Jansen, eFAST, RBD-FAST), screening (Morris, radial EE), moment-independent (delta, PAWN), derivative-based (DGSM), regression/meta-model based (HDMR, enhanced HDMR), Shapley effects, regional SA (RSA), discrepancy — [GitHub SALib source tree](https://github.com/SALib/SALib/tree/main/src/SALib). Its runtime deps include `multiprocess` (used for parallel analysis) — [PyPI SALib](https://pypi.org/project/SALib/).
- MOOSE Stochastic Tools ships its own C++ samplers, surrogates and reporters (details in the MOOSE section) — [GitHub idaholab/moose stochastic_tools](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools).
- QUEENS covers parameter studies, SA, surrogates, UQ and Bayesian inverse analysis with built-in resource/error management and HPC scaling — [GitHub queens-py/queens](https://github.com/queens-py/queens).
- Dakota 7.0 exposes "nearly all iterators and models" via Python bindings — [Dakota 7.0 release notes](https://snl-dakota.github.io/docs/7.0.0/users/misc/releasenotes/70.html).
- UM-Bridge decouples model and UQ method over HTTP, so a model in a container can be driven by any UQ client — [GitHub UM-Bridge](https://github.com/UM-Bridge/umbridge).
- emukit depends on emcee (MCMC) and is the Bayesian-optimisation/experimental-design/multi-fidelity emulation toolbox — [PyPI emukit](https://pypi.org/project/emukit/).

Additional capability notes (from prior knowledge, **not verified this session**):
- *scipy.stats.qmc*: Sobol', Halton, LatinHypercube (incl. optimised/strength-2), PoissonDisk, MultivariateNormalQMC; discrepancy measures; `scale`. No SA indices (but `scipy.stats.sobol_indices` exists since SciPy 1.11). Correlated inputs only via multivariate normal or manual transforms.
- *OpenTURNS*: very large distribution catalogue, copulas (Gaussian, Clayton, empirical, vine/Bernstein), Nataf/Rosenblatt transforms, LHS/optimised LHS, low-discrepancy sequences, Sobol/Saltelli/Jansen/Martinez estimators, HSIC, ANCOVA (correlated inputs), PCE (incl. sparse LARS), functional chaos Sobol indices, kriging/GP, reliability (FORM/SORM, subset sampling), Bayesian calibration (MCMC), Python wrapper of C++ core; `ot.PythonFunction` supports `n_cpus` / multiprocessing; otwrapy for distributed execution. Persalys = Qt GUI on top of it.
- *chaospy*: distributions incl. copulas, Rosenblatt transforms, quadrature/sparse grids, PCE (projection and regression), Sobol indices from PCE; pure-Python, numpoly backend.
- *UQpy*: distributions incl. copulas, MCMC samplers, LHS/stratified/adaptive kriging, PCE, GP, reliability (FORM/SORM/subset), SA (Morris, Sobol, Chatterjee, CramerVonMises, GSA), inference (Bayesian model selection).
- *PyApprox*: PCE, GP, sparse grids, multi-fidelity/MLMC/ACV estimators, Bayesian inference, OED; torch backend in 2.0.
- *SMT*: kriging variants (KRG, KPLS, KPLSK, GEKPLS), multi-fidelity kriging (MFK), RBF, IDW, mixed-integer GPs, sampling (LHS, full factorial), and an `egobox` Rust-backed sibling.
- *EasyVVUQ*: campaign object with encoders/decoders/executors, PC, SC (stochastic collocation), MC/Saltelli samplers, QMC; SQL database of runs; uses Dask/QCG-PilotJob for execution.
- *Dakota*: the most complete classical toolbox (LHS, sparse grids, PCE/SC, MLMC/ACV multifidelity, GP/Pecos surrogates, Bayesian calibration QUESO/DREAM/MUQ, optimisation), but a separate C++ installation.
- *MUQ*: C++/Python library for MCMC (incl. multilevel MCMC, DILI), modelling graphs, GPs; often used with UM-Bridge.

### Inferences
- **Correlated inputs**: none of SALib/scipy model input correlation natively; for geological parameters with dependence (e.g. porosity-permeability) a copula layer is needed. OpenTURNS is the strongest maintained option here (and offers SA estimators valid for correlated inputs: ANCOVA, Shapley); SALib's Shapley and HDMR can partially address it from samples.
- **API style**: SALib/scipy are functional NumPy-array APIs (sample -> evaluate yourself -> analyze), which matches WBGeo's component model (sampling component, run loop, analysis component) and Pydantic serialisation well. OpenTURNS uses its own `ot.Sample`/`ot.Point` data model, requiring conversion at component boundaries. EasyVVUQ, QUEENS and Dakota are *framework/driver* style: they own the run loop, run directory layout and database, which conflicts with WBGeo's "components are black boxes in a graph" model.

### Gaps
- Exact per-method lists for OpenTURNS 1.28, UQpy 4.2.1, SMT 2.15 and PyApprox 2.0 were not verified against their 2026 documentation.

---

## MOOSE Stochastic Tools module and GOLEM

### Takeaway
The Stochastic Tools Module (STM) is a full in-MOOSE UQ engine (samplers, distributions, MultiApps that run the physics input as sub-app per sample, PCE/GP/POD/regression surrogates, Sobol/Morris/statistics reporters, MCMC/active learning) and now has a Python driver (`StochasticControl`, built on `MooseControl`). Using it with GOLEM requires GOLEM to be compiled with `STOCHASTIC_TOOLS := yes` against a current MOOSE; GOLEM's Makefile has it switched off and GOLEM has had no code updates since 2023-12, so compatibility with current MOOSE is unverified and would need a rebuild of the GOLEM Docker image.

### Cited Findings
- STM purpose: "a toolbox designed for performing stochastic analysis for MOOSE-based applications"; memory optimisation: "sub-applications can be executed in batches and all objects utilizing sample data do so using a distributed sample matrix"; neural-network surrogates require compiling MOOSE with the libtorch C++ API; a "Python Utilities: StochasticControl" section exists — [MOOSE STM docs source](https://github.com/idaholab/moose/blob/next/modules/stochastic_tools/doc/content/modules/stochastic_tools/index.md) (the rendered page mooseframework.inl.gov returned HTTP 403 to automated fetch).
- STM samplers (`src/samplers`): MonteCarlo, LatinHypercube, Sobol, Morris, Quadrature, CartesianProduct, Cartesian1D, CSV, InputMatrix, VectorPostprocessor, DirectPerturbation, NestedMonteCarlo, AdaptiveImportance, ParallelSubsetSimulation, ActiveLearningMonteCarlo, AISActiveLearning, BayesianActiveLearning, GenericActiveLearning, AffineInvariantStretch, AffineInvariantDES, IndependentGaussianMH, PMCMCBase — [GitHub moose stochastic_tools/src/samplers](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools/src/samplers).
- Surrogates/trainers: GaussianProcess (+ ActiveLearningGaussianProcess), PolynomialChaos, PolynomialRegression, PODReducedBasis, NearestPoint — [src/surrogates](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools/src/surrogates), [src/trainers](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools/src/trainers).
- Reporters include SobolReporter, MorrisReporter, PolynomialChaosReporter, StatisticsReporter, CrossValidationScores, EvaluateSurrogate, StochasticReporter/StochasticMatrix, ParallelSolutionStorage, plus MCMC decision reporters (IndependentMHDecision, PMCMCDecision, AffineInvariant*Decision) and active-learning deciders (incl. BiFidelityActiveLearningGPDecision) — [src/reporters](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools/src/reporters).
- Likelihoods for Bayesian calibration: Gaussian, TruncatedGaussian, ExtremeValue, LinearSum; distributions: Normal, TruncatedNormal, Uniform, Lognormal, Beta, Gamma, Weibull, Logistic, JohnsonSB, StudentT, FDistribution, KernelDensity1D, Maxwellian — [src/likelihoods](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools/src/likelihoods), [src/distributions](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools/src/distributions).
- MultiApps: SamplerFullSolveMultiApp, SamplerTransientMultiApp, PODFullSolveMultiApp — [src/multiapps](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools/src/multiapps).
- `ParameterStudy` simplified syntax: the physics input "should be able to run independently"; parameters are perturbed via CommandLine syntax; QoIs are reporter/postprocessor values; StatisticsReporter by default computes mean and standard deviation with 90/95/99 % confidence intervals; sampling types include `monte-carlo` and `lhs` with distributions such as uniform/normal — [ParameterStudy docs source](https://github.com/idaholab/moose/blob/next/modules/stochastic_tools/doc/content/syntax/ParameterStudy/index.md).
- Python driver `moose_stochastic_tools/StochasticControl.py` (LGPL 2.1) imports `pyhit` and `moosecontrol.MooseControl, SubprocessPortRunner`; `StochasticRunOptions` has `num_procs`, `mpi_command`, `input_name` ("generated by StochasticControl"), `cli_args`, `min_procs_per_sample`, `multiapp_mode` (NORMAL, BATCH_RESET, BATCH_RESTORE, BATCH_KEEP_SOLUTION, BATCH_NO_RESTORE) and `ignore_solve_not_converge`; `class StochasticControl(MooseControl)` is "A MOOSE control interface for executing stochastic sampling runs using the StochasticTools module"; last changes 2025-11-24 and 2026-01-16 — [StochasticControl.py](https://github.com/idaholab/moose/blob/next/modules/stochastic_tools/python/moose_stochastic_tools/StochasticControl.py). Other Python utilities: visualize_sobol.py, visualize_statistics.py, poly_chaos_sobol_heatmap.py, make_histogram.py.
- MOOSE licence LGPL-2.1; repository pushed 2026-12-11; no versioned GitHub releases (tags only `v1.0.0`, `snapshot-20-10-27`) — [GitHub idaholab/moose](https://github.com/idaholab/moose). Current modules directory contains `heat_transfer`, `solid_mechanics` and still `tensor_mechanics` (last change 2025-10-10), and no `heat_conduction` directory — [moose/modules](https://github.com/idaholab/moose/tree/next/modules).
- GOLEM: GPL-3.0, only GitHub release v1.0 (2017-09-29), last commits 2024-05-09 (README) and 2023-12-03 ("Updated golem") — [GitHub ajacquey/golem](https://github.com/ajacquey/golem). Issues show recurring breakage with new MOOSE versions: #22 "Installation Error with current Moose Version" (2021), #24 "Update to new MOOSE" (2022), #25/#26 "Investigate test failure with new MOOSE" / "Fixed compiling error with new MOOSE" (2023-05) — [GOLEM issues](https://github.com/ajacquey/golem/issues?q=is%3Aissue).
- GOLEM `Makefile`: `ALL_MODULES := no`, `STOCHASTIC_TOOLS := no`, `POROUS_FLOW := no`, `HEAT_CONDUCTION := no`, `TENSOR_MECHANICS := no`, etc., then `include $(MOOSE_DIR)/modules/modules.mk` — [GOLEM Makefile](https://github.com/ajacquey/golem/blob/master/Makefile). README says GOLEM needs "a working and up-to-date installation of the MOOSE framework" — [GOLEM README](https://github.com/ajacquey/golem).

### Inferences
- **Using STM with GOLEM**: STM's sampler MultiApps launch the physics input as a sub-app *inside the same executable*, so the GOLEM binary must include the stochastic_tools module (set `STOCHASTIC_TOOLS := yes` and rebuild). Because GOLEM only links the framework today, and its Makefile still uses the old `HEAT_CONDUCTION`/`TENSOR_MECHANICS` switch names (MOOSE now has `heat_transfer`/`solid_mechanics`), a build against current MOOSE may need small fixes; history (issues #22-#26) shows GOLEM breaks periodically with MOOSE updates. This is Docker-image work (colleague's scope per local conventions).
- **Interaction with an external Python driver**, three options:
  1. *Python owns the loop* (recommended for WBGeo's first steps): WBGeo samples (scipy/SALib), writes one GOLEM input per sample (WBGeo already builds GOLEM inputs in `golem_model_builder.py`), runs containers in parallel, reads Exodus/CSV outputs, analyses with SALib. No GOLEM rebuild needed; works identically for SfePy.
  2. *STM owns the loop*: WBGeo writes a STM master input (`ParameterStudy` block) plus the nominal GOLEM input, runs one MPI job; batch modes (batch-reset/batch-restore) save memory and process startup for thousands of small runs; results come back as reporter JSON/CSV. Needs GOLEM+STM build. Best for very many cheap runs on HPC.
  3. *Hybrid*: `StochasticControl`/`MooseControl` from Python (via `pyhit` and a web-server control port) drive an STM run interactively, e.g. for active learning loops in Python. Requires the MOOSE Python packages (`pyhit`, `moosecontrol`) inside the container.
- STM covers only MOOSE apps; WBGeo's structural-modelling and SfePy steps still need a Python-side UQ layer, so a Python layer is needed anyway and STM would be an optional accelerator for the GOLEM step.

### Gaps
- The exact MOOSE version in the WBGeo GOLEM Docker image, and whether GOLEM compiles against MOOSE master of 2026-12, were not tested.
- Whether `moosecontrol`/`pyhit` are pip-installable outside a MOOSE conda environment was not verified.
- Rendered STM documentation (mooseframework.inl.gov) blocked automated access (HTTP 403); findings rely on the doc sources and source tree in the GitHub repository.

---

## Ensemble / workflow execution tools and how UQ libraries plug in

### Takeaway
For WBGeo, **joblib** (already present transitively via scikit-learn) or `concurrent.futures` is sufficient locally; **Dask** (with dask-jobqueue) or **Parsl** are the natural optional extras for SLURM. Snakemake suits file-based, reproducible HPC campaigns; Ray is heavy; QCG-PilotJob is stale; PSI/J is a thin job-submission abstraction. SALib/scipy are execution-agnostic (you map a function over a sample matrix), which makes any of these pluggable.

### Cited Findings
- joblib 1.6.0 (2026-08-31), BSD-3-Clause, Python >=3.10, only dep cloudpickle — [PyPI joblib](https://pypi.org/project/joblib/). scikit-learn 1.10.0 (2026-12-09) depends on joblib>=1.4.0 — [PyPI scikit-learn](https://pypi.org/project/scikit-learn/).
- Dask 2026.11.0 (2026-11-23), BSD-3-Clause, Python >=3.10 — [PyPI dask](https://pypi.org/project/dask/).
- Ray 2.61.0 (2026-12-05), Apache 2.0, deps incl. protobuf, msgpack, jsonschema — [PyPI ray](https://pypi.org/project/ray/).
- Snakemake 9.27.2 (2026-11-15), MIT, Python >=3.11, deps incl. gitpython, pulp, nbformat, jinja2 — [PyPI snakemake](https://pypi.org/project/snakemake/).
- Parsl 2026.11.30 (2026-11-30), Apache 2.0, Python >=3.10, deps pyzmq, typeguard, dill, psutil — [PyPI parsl](https://pypi.org/project/parsl/).
- PSI/J (psij-python) 0.9.11 (2025-05-30), MIT, repo pushed 2026-12-03 — [PyPI psij-python](https://pypi.org/project/psij-python/), [GitHub ExaWorks/psij-python](https://github.com/ExaWorks/psij-python).
- QCG-PilotJob 0.14.2 (2025-04-08), last push 2025-04-08 — [GitHub psnc-qcg/QCG-PilotJob](https://github.com/psnc-qcg/QCG-PilotJob).
- EasyVVUQ hard-depends on `dask[complete]` and `dask_jobqueue` for execution — [PyPI easyvvuq](https://pypi.org/project/easyvvuq/). SALib depends on `multiprocess` — [PyPI SALib](https://pypi.org/project/SALib/). OpenTURNS depends on dill and psutil — [PyPI openturns](https://pypi.org/project/openturns/).
- QUEENS advertises "parallel queries", "robust data, resource, and error management" and "smooth scaling from laptop to HPC cluster" — [GitHub queens-py/queens](https://github.com/queens-py/queens).
- MOOSE STM parallelises internally via MPI with `min_procs_per_app` and batch modes — [StochasticControl.py](https://github.com/idaholab/moose/blob/next/modules/stochastic_tools/python/moose_stochastic_tools/StochasticControl.py).

### Inferences
- Plug-in pattern: UQ library produces an `(N, d)` sample matrix -> executor maps "run WBGeo sub-workflow" over rows -> results collected into an array/xarray Dataset -> UQ library analyses. A thin executor interface (local joblib by default; Dask/Parsl/SLURM-array as optional backends) keeps the core dependency-free.
- Inside the Workbench Docker setup, GOLEM is invoked as a separate container per run; process-level parallelism (joblib loky/threads that launch containers) fits; Dask/Ray inside the py_runner container would add weight without clear benefit.
- For SLURM, a plain job array (one sample per task) is the lowest-friction option and works with any UQ library.

### Gaps
- No verification of Dask-jobqueue's or Parsl's current SLURM provider details this session.

---

## Key question: best lightweight core dependency for (a) sampling/distributions, (b) sensitivity analysis, (c) surrogates; what stays optional

### Takeaway
(a) **scipy.stats + scipy.stats.qmc** (already a WBGeo dependency; BSD); (b) **SALib** (MIT, small deps, broadest SA method set, already used in related project work) — pin to 1.5.x until WBGeo moves to NumPy 2, then 1.6+; (c) no surrogate library in core: start with **scikit-learn GaussianProcessRegressor / polynomial regression** (already a dependency) and offer **OpenTURNS** (LGPL; PCE, kriging, copulas, correlated-input SA, Bayesian calibration) as the main optional "advanced UQ" extra, with SMT/emukit/PyApprox/UM-Bridge/emcee/PyMC as further optional extras. Keep MOOSE STM as an optional GOLEM-side accelerator, not a WBGeo dependency.

### Cited Findings
- scipy is BSD-licensed and already required; current 1.18.1 needs Python >=3.12 and NumPy >=2 — [PyPI scipy](https://pypi.org/project/scipy/); WBGeo currently pins scipy==1.17.1 (local `requirements.txt`).
- SALib 1.6.0: MIT, deps matplotlib, multiprocess, numpy>=2, pandas>=2, scipy — [PyPI SALib](https://pypi.org/project/SALib/).
- OpenTURNS 1.28: LGPL-3.0-or-later, only dill and psutil as Python deps (C++ core shipped in the wheel) — [PyPI openturns](https://pypi.org/project/openturns/).
- chaospy inactive since 2025-08-29 — [GitHub chaospy](https://github.com/jonathf/chaospy); UQpy pins numpy==1.26.4/torch~=2.2.2 — [PyPI UQpy](https://pypi.org/project/UQpy/); EasyVVUQ pins numpy<2 and pulls dask[complete] — [PyPI easyvvuq](https://pypi.org/project/easyvvuq/).
- PyApprox 2.0 requires torch>=2.0 and numpy>=2 — [PyPI pyapprox](https://pypi.org/project/pyapprox/); Dakota Python API not on PyPI and tied to Python 3.13 — [Dakota 7.0 release notes](https://snl-dakota.github.io/docs/7.0.0/users/misc/releasenotes/70.html); QUEENS source-only, Unix-only — [GitHub queens](https://github.com/queens-py/queens).

### Inferences
- Suggested extras layout: `wbgeo[uq]` = SALib (+ scipy already); `wbgeo[uq-advanced]` = openturns; `wbgeo[surrogates]` = smt and/or emukit+GPy; `wbgeo[bayes]` = emcee (light) or pymc (heavy: pytensor+numba+arviz); `wbgeo[hpc]` = dask+dask-jobqueue or parsl; `umbridge` as an optional bridge to expose WBGeo/GOLEM models to external UQ tools (MUQ, QUEENS, Dakota, UQLab) without depending on them.
- SALib's lack of an input-distribution/correlation model means WBGeo should own a small Pydantic "uncertain parameter" schema (name, distribution, bounds/params, optional correlation/copula) and translate it to scipy/SALib problem dicts or OpenTURNS `JointDistribution`; this keeps library choice swappable and the schema serialisable for the Workbench.
- For MLMC/multi-fidelity (e.g. coarse vs fine meshes), PyApprox is the most complete maintained Python option but requires NumPy 2 and torch; Dakota 7 is the alternative but is a separate install.

### Gaps
- No benchmark comparing estimator quality/performance between SALib, OpenTURNS and STM Sobol was found or run.

---

## Key question: data formats for ensemble inputs/outputs and handling many large spatial outputs

### Takeaway
Store the **design/parameters and scalar QoIs as a tidy table** (CSV/Parquet or an xarray Dataset with a `sample` dimension), and **large spatial outputs in chunked array stores** — xarray + Zarr (one chunk per sample, or per sample block) or NetCDF4/HDF5 — with mesh/grid geometry stored once. WBGeo already depends on netCDF4; xarray/Zarr/h5py are all permissively licensed, maintained, and Python 3.12-ready, but current xarray and Zarr 3 require NumPy >= 2.

### Cited Findings
- xarray 2026.12.0 (2026-12-03), Apache-2.0, Python >=3.12, numpy>=2.2, pandas>=2.3 — [PyPI xarray](https://pypi.org/project/xarray/).
- zarr 3.4.2 (2026-10-27), MIT, Python >=3.12, numpy>=2, numcodecs — [PyPI zarr](https://pypi.org/project/zarr/).
- netCDF4 1.7.5.1.post1 (2026-10-23), MIT, Python >=3.11 — [PyPI netCDF4](https://pypi.org/project/netCDF4/); WBGeo pins netCDF4==1.7.2 (local `requirements.txt`).
- h5py 3.16.0 (2026-03-06), BSD-3-Clause, numpy>=1.21.2 — [PyPI h5py](https://pypi.org/project/h5py/).
- ArviZ 1.3.0 is built on xarray (`arviz_stats[xarray]`) — [PyPI arviz](https://pypi.org/project/arviz/), i.e. the Bayesian ecosystem standardises on xarray/NetCDF (InferenceData).
- EasyVVUQ stores run metadata in an SQL database (SQLAlchemy dependency) — [PyPI easyvvuq](https://pypi.org/project/easyvvuq/). MOOSE STM keeps a distributed sample matrix and offers `ParallelSolutionStorage`/`SolutionContainer` reporters for field snapshots and POD — [STM reporters](https://github.com/idaholab/moose/tree/next/modules/stochastic_tools/src/reporters); STM ParameterStudy outputs QoIs and statistics, with users optionally doing "their own analysis using outputs, such as CSV or Exodus" — [ParameterStudy docs source](https://github.com/idaholab/moose/blob/next/modules/stochastic_tools/doc/content/syntax/ParameterStudy/index.md).

### Inferences
- Practical layout for WBGeo: `ensemble.zarr` (or `.nc`) with dims `(sample, cell)` for per-cell fields on a fixed mesh (lith_block, temperature, pressure), `(sample, param)` for inputs, attrs with the serialised Pydantic parameter schema, seed and code version; geometry (mesh nodes/cells) stored once. Chunk along `sample` so each run can write its own chunk concurrently (Zarr allows parallel writes to separate chunks; NetCDF4/HDF5 parallel writes need MPI-enabled builds).
- Structural-model ensembles on **different meshes per sample** (geometry uncertainty changes the mesh) cannot share a cell dimension: either evaluate on a common regular "probe" grid (natural for WBGeo's RegularGrid lithology/scalar fields) or keep per-sample files and store only QoIs centrally.
- Keep raw simulator outputs (Exodus from GOLEM, VTK/HDF5 from SfePy) per run directory and extract QoIs + downsampled fields into the central store; this matches WBGeo's "results are self-contained" principle while keeping the ensemble store analysable.
- Because the WBGeo stack is on NumPy 1.26, adopting current xarray/Zarr 3 is again tied to the NumPy 2 migration; netCDF4 (already present) + plain h5py work today.

### Gaps
- No library-specific official guidance ("best practice for storing UQ ensembles of large spatial fields") was located in this session; the recommendations above are inferences from the libraries' capabilities.
- Pre-NumPy-2-compatible versions of xarray/zarr (last versions supporting NumPy 1.26) were not looked up.
