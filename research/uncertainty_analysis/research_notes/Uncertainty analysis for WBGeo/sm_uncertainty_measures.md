# Uncertainty measures and visualisations for ensembles of 3D structural geological models

Scope: measures that summarise an ensemble of structural models (lithology blocks on a grid, scalar fields, surfaces). For each measure: formula, what it shows, how it is computed and stored, and its limits. The goal is to decide what WBGeo should provide after an ensemble run.

Research status (2026-12-11): 18 tool calls. Full text was read for Pirot et al. 2022 (GMD, loopUI), Wellmann 2013 (Entropy), and Pakyuz-Charrier et al. 2019 (Solid Earth). The other papers were confirmed from abstracts and metadata only. The Wellmann & Caumon 2018 review (HAL) was blocked by bot protection. The Lindsay et al. 2012 PDF downloaded, but its text could not be extracted (no PDF tools installed).

## Per-cell measures: unit probability, Shannon entropy, fuzzy entropy, stratigraphic variability/cardinality, joint/conditional entropy, mutual information

### Takeaway
The standard toolbox is per-cell, computed from N realisations on one shared grid: unit probability p_i(x), then Shannon entropy H(x) = −Σ p_i log p_i, then cardinality / stratigraphic variability. All are O(N) in time and need only one count array of shape (n_cells, n_units) as storage. Joint entropy, conditional entropy and mutual information (Wellmann 2013) extend this to correlations between cells and to "data worth", for example how much a planned borehole would reduce uncertainty.

### Cited Findings
- **Unit probability field.** In the information-entropy approach, probability functions for each unit are estimated at each subsurface location from a suite of generated models. Entropy is then evaluated per location. — [Wellmann & Regenauer-Lieb 2012, Tectonophysics 526–529, 207–216 (record)](https://sci.utah.edu/~kpotter/Library/Papers/wellman:2012:IEQM/index.html); described the same way in [Schweizer et al. 2017, Solid Earth 8, 515–530, doi:10.5194/se-8-515-2017](https://se.copernicus.org/articles/8/515/2017/)
- **Ensemble size in practice.** Probabilities are estimated by Monte Carlo over realisations. The Wellmann 2013 drill-hole example uses 1000 realisations. Joint probability tables for any pair of cells come from the same realisations. — [Wellmann 2013, Entropy 15(4), 1464–1485, doi:10.3390/e15041464](https://mdpi.com/1099-4300/15/4/1464)
- **Shannon entropy per cell.** H(X(r)) = −Σ_i p_i(r) log₂ p_i(r), in bits. The maximum is H_max = log₂ n for a uniform distribution over n outcomes. H = 0 where all realisations agree. H = 1 bit where two units are equally likely, for example at the mean depth of an uncertain contact. — [Wellmann 2013](https://mdpi.com/1099-4300/15/4/1464)
- **Original framing.** The 2012 paper proposes information entropy as an objective quality measure for comparing models and evaluating observations. It identifies uncertain regions, including in complex geometries, and gauges the overall uncertainty of a geological unit. It was a first feasibility test on synthetic models. — [Wellmann & Regenauer-Lieb 2012 (record)](https://sci.utah.edu/~kpotter/Library/Papers/wellman:2012:IEQM/index.html)
- **Joint entropy.** H(X₁,X₂) = −Σ_i Σ_j p_ij log₂ p_ij. — [Wellmann 2013](https://mdpi.com/1099-4300/15/4/1464)
- **Conditional entropy.** H(X₂|X₁) = Σ_i p_i(x₁) H(X₂|X₁=i), with H(X₁,X₂) = H(X₂|X₁) + H(X₁) and H(X₂|X₁) ≤ H(X₂). It reads directly as the uncertainty that remains after observing X₁, and it is not symmetric. — [Wellmann 2013](https://mdpi.com/1099-4300/15/4/1464)
- **Mutual information.** I(X₁;X₂) = H(X₁) + H(X₂) − H(X₁,X₂). It is non-negative and symmetric, and I(X;X) = H(X). Wellmann finds it more interpretable than joint entropy for showing spatial correlation. — [Wellmann 2013](https://mdpi.com/1099-4300/15/4/1464)
- **Data worth / drilling.** Multivariate conditional entropy H(X_m | X₁..X_n) = H(X₁..X_n, X_m) − H(X₁..X_n) gives the uncertainty that remains at X_m after drilling to a given depth. It decreases monotonically along the drill path. Summing pairwise conditional entropies gives only an upper bound and underestimates the remaining uncertainty, so the full multivariate form is needed. — [Wellmann 2013](https://mdpi.com/1099-4300/15/4/1464)
- **Example numbers (1-layer drill case).** Top at 30 ± 5 m and thickness 30 ± 5 m, so the base is at about 60 ± 7 m. Entropy peaks (1 bit) at 30 m and 60 m. The least uncertain point in the layer is near 43 m, not 45 m, because the base varies more than the top. — [Wellmann 2013](https://mdpi.com/1099-4300/15/4/1464)
- **Cardinality (stratigraphic variability).** Cardinality is the number of distinct values at a voxel across the ensemble. For continuous fields (scalar field, depth) the variants are range (max − min) and standard deviation. It is "inappropriate when models have different numbers of lithological units", and range and std are sensitive to extreme values. — [Pirot et al. 2022, GMD 15, 4689–4708, doi:10.5194/gmd-15-4689-2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Stratigraphic variability, Lindsay et al. (2012).** It was introduced to show how many lithologies could occur at a point of the model volume. The model suite came from perturbing orientation data, and the case study was the Gippsland Basin. Citation: Lindsay, Aillères, Jessell, de Kemp, Betts 2012, Tectonophysics 546, 10–27, doi:10.1016/j.tecto.2012.04.007. — [EGU2014 abstract summarising it](https://meetingorganizer.copernicus.org/EGU2014/EGU2014-3393.pdf); [in-press PDF](https://tectonique.net/references/Lindsay%20et%20al%202012%20uncertainty%20visualisation_inpress.pdf)
- **Shannon entropy in loopUI.** H = −Σ p_i ln p_i. It is finer than cardinality because it weights how often each value occurs. A "continuous entropy" variant applies it to continuous fields with 50 regular bins. That variant depends on the class proportions and correlates poorly with range and std. Local indicators cost O(n) in ensemble size. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Fuzzy set entropy.** The reference list of Wellmann & Regenauer-Lieb 2012 cites Zadeh (fuzzy sets), De Luca & Termini 1972 (non-probabilistic entropy for fuzzy sets) and Yager 1995 (entropy and fuzziness). This suggests the paper discusses fuzzy set entropy, but I could not confirm the formula or its role. — [record of the 2012 paper](https://sci.utah.edu/~kpotter/Library/Papers/wellman:2012:IEQM/index.html)
- **Tracking how uncertainty changes as data are added.** Schweizer et al. compare voxel entropy across successively more complex models of Staufen, Germany. Different data types affect uncertainty and geometry in different ways. — [Schweizer et al. 2017](https://se.copernicus.org/articles/8/515/2017/)
- **Typical entropy values.** In a GeoModeller Monte Carlo study, entropy is about 0.20–0.40 around interfaces and 0.50–0.70 at triple points and ambiguous areas. Entropy "halos" around contacts are about 70 m wide, and about 100 m at triple points, in a 1 km model. — [Pakyuz-Charrier et al. 2019, Solid Earth 10, 1663–1684, doi:10.5194/se-10-1663-2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)

### Inferences
- The minimal stored product for WBGeo is a per-cell count array (n_cells × n_units, int). Every per-cell measure can be derived from it on demand: probability per unit, entropy, cardinality, and the most likely unit (argmax). This fits the "results are self-contained" rule. Storing realisations as well is only needed for joint/conditional entropy and mutual information, and for model-level measures.
- Use an explicit log base and normalisation (bits, or H / log n_units in [0,1]). The sources mix ln (Pirot) and log₂ (Wellmann), so users comparing values across tools need to know which is used.
- Conditional entropy along a proposed borehole is the most decision-relevant measure ("where to drill"). It needs the full set of realisations, not only the marginal counts.
- Scalar-field ensembles (WBGeo groups store scalar fields) support continuous per-cell measures: mean, std and percentiles of the scalar value. These are only comparable across realisations if the scalar fields are normalised the same way. That requirement is my own reasoning; the sources do not address it.

### Gaps
- Exact fuzzy set entropy formula as used for geomodels. Not retrieved; full text of Wellmann & Regenauer-Lieb 2012 needed.
- Exact Lindsay 2012 stratigraphic variability formula and any normalisation. The PDF could not be read. Pirot 2022 treats it as cardinality.
- Whether "total model entropy" is a mean over cells or a sum. Wellmann 2013 gives no formula, and the 2012 paper was not read in full.

## Surface-based measures: spaghetti plots, depth/thickness spread, probability of surface presence

### Takeaway
Surface measures appear in the literature mostly as practice (2D section overlays, depth and thickness statistics), with few formal definitions. They are cheap if each realisation's surfaces (or per-column depth maps) are stored. Lindsay et al. 2013 add geometric "geodiversity" metrics per realisation (depth, volume, contact area, curvature, complexity) that serve as model-level summaries.

### Cited Findings
- **Geodiversity metrics.** For each realisation of a Gippsland Basin model suite, Lindsay et al. compute depth, volume, contact surface area, curvature and geological complexity. PCA then identifies the geometric traits that matter most. Lindsay, Jessell, Ailleres, Perrouty, de Kemp, Betts 2013, Tectonophysics 594, 27–37, doi:10.1016/j.tecto.2013.03.013. — [IRD record](https://www.documentation.ird.fr/hor/fdi:010060458/bib)
- **Geophysical metrics.** An Ashanti Greenstone Belt follow-up adds geophysical metrics (Geophys. J. Int. 2013, 195, 903–922). — [same search context, Monash record](https://research.monash.edu/en/publications/categorising-features-of-geological-terranes-with-geodiversity-me/)
- **Curvature variability.** Lindsay et al. 2013 is cited for curvature variability computed on triangulated surfaces. — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **Thickness ensembles in LoopStructural.** Grose builds 100 realisations of a Hamersley-region model by varying stratigraphic thickness, to show the resulting 3D variability. — [Grose blog 2021](https://lachlangrose.github.io/research/2021/06/13/3d-uncertainty-thickness-variation.html)
- **Spaghetti plots.** An ensemble spaghetti plot draws one contour per member at a fixed value. Tight bundles mean agreement; spread means uncertainty. The concept comes from meteorology; I found no geomodelling-specific definition. — [earthkit-plots example](https://earthkit-plots.readthedocs.io/en/stable/examples/examples/contour/contour-spaghetti.html); [Wikipedia: Spaghetti plot](https://en.wikipedia.org/wiki/Spaghetti_plot)
- **Visualisation in studies.** Studies show uncertainty mainly on vertical cross sections, e.g. N–S sections at 250/500/750 m with entropy halos and circled topological changes. — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)

### Inferences
- For a workbench, the simplest surface measures follow from per-realisation depth maps of each interface (z(x,y) per surface per realisation): mean, std, P10/P50/P90 depth, thickness std between consecutive surfaces, and the fraction of realisations in which a surface exists in a column ("probability of surface presence"). This is my own construction; I found no source with a formal definition.
- A 2D section spaghetti plot (one contact line per realisation on a section) needs no new storage beyond realisations. It is the most intuitive view for geoscientists, and it complements the entropy section.
- The probability of a unit being present in a column also follows from the per-cell count array: max over z of p_unit.

### Gaps
- No peer-reviewed source found that formally defines "probability of surface presence" or standardises depth/thickness percentile maps for structural ensembles. The Wellmann & Caumon 2018 review likely covers this, but it could not be read (HAL access blocked).

## Topology-based measures: topology graphs and their variability, fault network topology

### Takeaway
Topology is captured as an adjacency matrix between units (and faults) per realisation. Its half-vectorisation is a binary "topological signature". Hamming distance between signatures plus clustering (DBSCAN) groups realisations into topologically distinct families. Per-cluster entropy is then sharper than global entropy. These measures are grid-dependent: low resolution creates spurious or missing contacts.

### Cited Findings
- **Concept papers.** Thiele, Jessell, Lindsay, Ogarko, Wellmann, Pakyuz-Charrier 2016, "The topology of geology 1: Topological analysis", J. Struct. Geol. 91, 27–38. Thiele, Jessell, Lindsay, Wellmann, Pakyuz-Charrier 2016, "The topology of geology 2: Topological uncertainty", J. Struct. Geol. 91, 74–87. Part 2 introduces "topological uncertainty": quantifying differences in the relationships between geological units across a model ensemble. — [Solid Earth reply listing references](https://se.copernicus.org/preprints/se-2016-174/se-2016-174-AC1-supplement.pdf); [scinapse record](https://scinapse.io/papers/2510877283)
- **Adjacency matrix and signature.** Each realisation is voxelised. A symmetric Boolean adjacency matrix A (n_units × n_units) is built: 1 for contact, 0 for separation, and the diagonal for unit presence. The half-vectorisation vech(A) is a binary word of length n(n+1)/2, the "basic topological signature". — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **Distance and clustering.** Hamming distance (XOR and count) between signatures, then DBSCAN clustering (parameters ε, P_min). — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **Per-cluster edge entropy.** E_ij = −p_ij log p_ij − (1−p_ij) log(1−p_ij), where p_ij is the fraction of models in the cluster in which units i and j touch. Because entropy is convex, per-cluster uncertainty indices are ≤ the global index. — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **Topological stationarity plot.** Cumulative number of distinct signatures against number of models; it shows whether the ensemble has explored the topological space. In a high-confidence run, about 5 % of models were topologically distinct (55 signatures from about 1000 models, 6 above a significance threshold of 60 occurrences). In a low-confidence run, the last third of topologies only appeared in the final 70 % of models, which signals that the ensemble had not converged. — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **Grid dependence.** Adjacency from discretised grids is "prone to discretization artifacts when resolution is too low". Triangulated interfaces are suggested as a remedy. — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **Fault contacts.** A ternary signature that separates normal (stratigraphic) contacts from faulted ones is proposed, but not implemented. — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **Graph distances in loopUI.** loopUI builds first-order adjacency matrices from categorised voxets. Distances are the structural Hamming distance (sum of absolute differences, requires the same vertex set) and the Laplacian spectral distance (Shimada et al. 2016). Graph edit distance (NP-complete) and Jaccard distance were not computed. Attributed graphs (ages, properties) are left for future work. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Topology as a proxy for flow.** A later Pirot preprint represents geological models as graphs to approximate groundwater-flow dissimilarity, with faults as barriers or conduits. — [GMD preprint gmd-2024-154](https://gmd.copernicus.org/preprints/gmd-2024-154/gmd-2024-154-manuscript-version2.pdf)

### Inferences
- For WBGeo, the adjacency matrix per realisation can be computed cheaply from `lith_block` by face-neighbour comparison on a RegularGrid. Storing it per realisation (n_units² bits) is tiny. Fault blocks / `domain_map` would allow adding fault–unit adjacency, which gives fault network topology.
- On an OctreeGrid, adjacency needs the cell neighbour structure (faces between cells of different levels). It could also be computed from the dual-contoured surfaces, which matches the "triangulated interfaces" remedy in the source.
- A topological stationarity plot is a cheap convergence check for the ensemble size and is worth offering.

### Gaps
- Details of the Thiele 2016 algorithm (pynoddy-based topology extraction, fault-specific edges) were not read in full text. I found no source that confirms pynoddy was used in Part 2.
- No source found specifically on fault network topology (fault–fault abutting relationships) over ensembles.

## Model-level measures: dissimilarity metrics, clustering, MDS, representative realisations

### Takeaway
Model-level analysis follows the distance-based framework of Caers and co-workers. Define a pairwise dissimilarity d(m_a, m_b), build an N×N matrix (O(N²)), embed it with MDS, then cluster (k-medoids/kernel methods or DBSCAN). Medoids serve as "representative realisations". loopUI (Pirot et al. 2022) is the most complete open-source catalogue of geomodel dissimilarities. Schweizer et al. 2017 use simple voxel-wise Jaccard and city-block distances.

### Cited Findings
- **Distance measures between models.** Schweizer et al. propose the city-block distance and the Jaccard distance to compare models directly, in addition to voxel entropy. — [Schweizer et al. 2017](https://se.copernicus.org/articles/8/515/2017/)
- **Histogram dissimilarity (loopUI).** Jensen–Shannon divergence between the unit proportion histograms of two voxets. JSD(P‖Q) = ½ KL(P‖M) + ½ KL(Q‖M), with M = (P+Q)/2. It compares 1-point statistics only (global proportions). — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Semivariogram dissimilarity.** Empirical γ̂(h_i) = 1/(2N_i) Σ (Z(s_j) − Z(s_k))². The models are compared with a weighted l₂ norm, weights 1/h_i, which emphasises short lags. The variogram is omnidirectional, so it is insensitive to anisotropy. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Connectivity dissimilarity.** Lag connectivity τ(h) = Prob(s ↔ s+h | X(s)=1, X(s+h)=1), with face connectivity. The global percolation metric is Γ = Σ_i p_i², where p_i is the proportion of the i-th connected component; the complement is computed for X = 0. It captures barriers and flow paths that histograms and variograms miss, but it is computationally heavier. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Multiple-point histogram (MPH).** Search-window patterns are clustered with k-means (10 clusters). Cluster representatives are compared, with stochastic upscaling (halving per level). — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Wavelet dissimilarity.** Haar decomposition (PyWavelets) at all levels, then the mean JSD over coefficient histograms. It has low sensitivity to the choice of wavelet. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **MDS in loopUI.** MDS of the histogram-dissimilarity matrix separates three conceptual scenarios in 2D (one scenario forms a distinct cluster). Cross-plots of the different dissimilarities show how far they agree. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Cost.** Local indicators are O(n); global (pairwise) indicators are O(n²). All voxets must share the same dimensions. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Code.** loopUI-0.1, a Python package with notebooks. — [Zenodo doi:10.5281/zenodo.5656151](https://doi.org/10.5281/zenodo.5656151) (cited in [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html))
- **Practitioner survey (35 responses, 2019–2020).** About 10 % of practitioners quantify and propagate input-data uncertainty, about 20 % treat it qualitatively and about 70 % ignore it. The barriers are missing data uncertainty, computing time, poor tracking of assumptions, and complexity. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Distance-based framework (Caers school).** Suzuki & Caers 2008 (Math. Geosci. 40(4), 445–469) and Suzuki, Caumon & Caers 2008 (Comput. Geosci. 12, 105–119) parameterise structural uncertainty by distances between models and screen them against dynamic data. Scheidt & Caers 2009 (Math. Geosci. 41(4), 397–419) represent spatial uncertainty with distances and kernels. The recommended practice is to choose a distance that correlates with the difference in the target response. — [Springer Suzuki & Caers 2008](https://link.springer.com/doi/10.1007/s11004-008-9186-0); [Suzuki et al. 2008](https://link.springer.com/article/10.1007/s10596-007-9063-9); [Caers, Park & Scheidt chapter](https://link.springer.com/referenceworkentry/10.1007/978-3-642-27793-1_29-3)
- **Which distance Suzuki & Caers used.** A 2019 arXiv paper says Suzuki & Caers 2008 and Scheidt & Caers 2009 use a wavelet-decomposition distance and an MDS + kernel smoothing pipeline. The often-cited "Hausdorff distance" association is not confirmed. Suzuki et al. 2008 only cite Huttenlocher's Hausdorff paper in their reference list. — [arXiv 1901.09998](https://ar5iv.arxiv.org/html/1901.09998)
- **PCA of geodiversity metrics.** Lindsay et al. 2013 use PCA on per-model geodiversity metrics to find the extremes of the model space. — [IRD record](https://www.documentation.ird.fr/hor/fdi:010060458/bib); [EGU2014 abstract](https://meetingorganizer.copernicus.org/EGU2014/EGU2014-3393.pdf)

### Inferences
- A practical WBGeo default: the voxel mismatch fraction (Hamming/Jaccard on `lith_block`, the Schweizer city-block/Jaccard style), then classical MDS, then k-medoids. The medoid of the whole ensemble is the "most representative realisation", and the medoid per cluster represents each scenario. Topological Hamming distance is a second, grid-robust-ish distance. This is my recommendation, not a sourced recommendation.
- The "most likely model" (argmax of p per cell) is not itself a valid realisation (it can break geological rules). The medoid is a real realisation. Offering both, clearly labelled, avoids confusion.

### Gaps
- No source found that compares representative-realisation methods for structural geomodels. Medoid against the "closest to mean probability" approach is untested in the literature I found.
- I found no Wasserstein / optimal-transport distance for 3D structural ensembles in peer-reviewed form. It only appears in the 2024 Pirot preprint, for binary images.

## Visualisation practice and tools/libraries

### Takeaway
In practice: 2D cross sections of probability and entropy (the most common), 3D voxel views, histograms and cross-plots of global indicators, MDS scatter plots, and topology occurrence bar charts or stationarity curves. Open tools: loopUI (most complete indicator set), GemPy + gempy_probability (Pyro-based Bayesian/MC, ensemble generation), LoopStructural (ensembles via parameter perturbation), pynoddy (kinematic ensembles, topology). Most entropy and probability calculations are custom NumPy code.

### Cited Findings
- **loopUI visualisation.** Voxet sections and 3D views for cardinality and entropy; MDS, cross-plots and density plots for global indicators. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Topology visualisation.** Sections with entropy halos and circled topological changes, stationarity graphs, occurrence bar charts, and entropy matrices. — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **GemPy Probability.** Extends GemPy with uncertainty quantification and stochastic modelling on the Pyro probabilistic programming framework; Monte Carlo or Bayesian inference gives model realisations. Theory reference: de la Varga et al. 2019 (GemPy 1.0, GMD). — [gempy_probability docs](https://gempy-project.github.io/gempy_probability)
- **Bayesian inversion workflows built on gempy_probability.** Gravity, EnMap lithology classification and joint inversion. — [Terranigma tutorials](https://terranigma-solutions.github.io/Mineye-Terranigma/examples_probabilistic/06_enmap_inversion.html)
- **LoopStructural.** LoopStructural 1.0 (Grose et al. 2021, GMD 14, 3915–3937) is a modular modelling library. Its uncertainty indicators are in the separate loopUI package. — [GMD metrics page](https://gmd.copernicus.org/articles/14/3915/2021/gmd-14-3915-2021-metrics.html); [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **pynoddy.** pynoddy 1.0 (Wellmann, Thiele, Lindsay, Jessell 2016, GMD 9, 1019) is an experimental platform for automated kinematic and potential-field modelling. It is the basis of the topology work by the same group. — [GMD 9, 1019](https://gmd.copernicus.org/articles/9/1019/2016/gmd-9-1019-2016.pdf)
- **Review.** Wellmann & Caumon 2018, "3-D structural geological models: Concepts, methods, and uncertainties", Advances in Geophysics 59, 1–121, doi:10.1016/bs.agph.2018.09.001. It has sections on uncertainty classification, propagation and visualisation, and is open access on HAL. — [HAL record](https://hal.univ-lorraine.fr/hal-01921494)

### Inferences
- WBGeo already has 2D section plots (lithology with nearest-neighbour drawing). The lowest-effort, highest-value visualisations are the same section plotter fed with p_unit, entropy and cardinality fields, plus a spaghetti overlay of contacts. MDS scatter plots and topology bar charts fit inspector components.

### Gaps
- Content of the Wellmann & Caumon 2018 uncertainty-visualisation section not read (HAL returned bot protection). It should be read manually for recommended practice.
- I found no evidence of a built-in entropy function in current GemPy (v3) docs. It is probably user code; unconfirmed.

## Grid dependence and adaptive (octree) grids

### Takeaway
All voxel-based indicators assume that every realisation shares one identical regular grid (loopUI requires the same voxet dimensions). Topology and connectivity measures are known to suffer discretisation artefacts at low resolution. I found no literature on comparing ensembles computed on adaptive or octree grids. WBGeo must define its own approach.

### Cited Findings
- **Same grid required.** All voxets in a loopUI ensemble must have the same dimensions. Multi-scale comparisons use upscaling by halving the grid per dimension. The paper does not analyse how resolution changes indicator values. — [Pirot et al. 2022](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)
- **Discretisation artefacts in topology.** Voxel adjacency is "prone to discretization artifacts when resolution is too low"; use triangulated interfaces instead. — [Pakyuz-Charrier et al. 2019](https://se.copernicus.org/articles/10/1663/2019/se-10-1663-2019.html)
- **Cell size not analysed.** Wellmann 2013 uses 10 m cells and does not analyse cell-size dependence; it only mentions "numerical noise". — [Wellmann 2013](https://mdpi.com/1099-4300/15/4/1464)
- **Typical practitioner resolutions.** About 1 km (regional), about 100 m (brownfields), about 10 m (mine scale). — [Pirot et al. 2022 survey](https://gmd.copernicus.org/articles/15/4689/2022/gmd-15-4689-2022.html)

### Inferences (no source; own reasoning, flag as such)
- Per-cell entropy and probability are intensive, so they do not depend on grid size at a given point. Aggregates over the model do: total or mean entropy, and the number of uncertain cells. Aggregates should be volume-weighted: mean H = Σ_c V_c H_c / Σ_c V_c. This makes regular and octree grids comparable and makes the result independent of refinement.
- Octree ensembles: if every realisation is refined adaptively, the cell sets differ between realisations, so per-cell counting is not defined. Options:
  - (a) evaluate all realisations on one shared grid. This is either a common regular grid, or a fixed octree built once (for example, refined where the union of realisations has contacts, or refined by entropy) and reused for every realisation.
  - (b) resample each realisation's `lith_block` to a common evaluation grid by point queries at cell centres.
  - (c) compute surface-based and topology measures from the dual-contoured meshes, which avoids the voxel grid altogether.

  Option (a) with a fixed shared grid is the simplest and fits the WBGeo rule that per-cell octree arrays are aligned with `frame.cells`.
- Interface uncertainty concentrates where the octree refines (near contacts), so an entropy-driven refinement is a natural fit. Using the probability or entropy field as the refinement criterion for the next run is speculative and untested.
- Entropy "halo" width around contacts reflects contact position uncertainty, but it is blurred by cells coarser than the halo. A cell size well below the expected position std is needed for halos to be meaningful.

### Gaps
- No published method found for uncertainty indicators on adaptive or octree grids, or for comparing ensembles across different grids. This needs further targeted search or an in-house design.
- No quantitative study found on how entropy or cardinality maps change with voxel size.
