# Input data uncertainty: separate axes and correlated shifts (follow-up research, 2026-12-15)

Two questions from the discussion before stage 2:

- **A1:** Should X, Y and Z have their own spread? For layered units it is common to vary
  only Z.
- **A2:** Should points move together (correlated shifts), not independently? What is
  typically done?

The earlier research found no primary source on correlated perturbations (gap in
`sm_uncertainty_sources_and_sampling.md`). This follow-up fills part of that gap.

## Findings

### Only Z, or separate axes

- **GemPy 1.0 (de la Varga, Schaaf & Wellmann 2019, GMD 12, 1–32, DOI 10.5194/gmd-12-1-2019), Sect. 3.4.1:**
  - "we fit a normal distribution of standard deviation 300 m around the Z axis of the
    interface points [...] we allow the interface points that define the model to oscillate
    independently along the Z axis randomly";
  - "The choice of only perturbing the Z axis is merely due to computational limitations.
    Uncertainty tends to be higher in this direction (e.g., wells data or seismic velocity);
    however, there is a lot of room for further research on the definition of prior data [...]
    in both directions".
- **Stamm, de la Varga & Wellmann (2019), Solid Earth 10, 2015–2043, DOI 10.5194/se-10-2015-2019, Sect. 2.2.2:**
  - "We include uncertainties by assigning them to the z positions of points that mark layer
    interfaces [...] As the z position is the most sensible parameter for predominantly
    horizontal layers, we can hereby not only implement uncertainties regarding layer surface
    positions in depth, but also layer thicknesses, geometrical shapes, and degree of fault
    offset."
- **Roxar RMS workflow (Bárbara et al. 2019, Solid Earth 10, 1597–1619, DOI 10.5194/se-10-1597-2019), Sect. 3.3:**
  - horizons are perturbed vertically only: "Vertically, the residual is defined by a standard
    deviation value, whereas its lateral continuity is determined by a variogram";
  - faults are perturbed laterally ("changing laterally within the interpreted envelope",
    Sect. 3.2).
- **MCUE (Pakyuz-Charrier et al. 2018, Solid Earth 9, 385–402):** isotropic normal on all
  three coordinates, σ = 25 m (see the earlier notes).

**Summary:**
- Z only is the most common choice for horizons from boreholes and seismic.
- Faults are moved sideways.
- Isotropic perturbation is used for mapped contacts (GPS-like errors).
- No source uses three independent axis spreads explicitly. "Vertical vs. horizontal" is
  the distinction in practice.

### Correlated shifts

From fully independent to fully shared:

1. **Independent per point:**
   - MCUE (Pakyuz-Charrier et al. 2018: "MCUE may sample from disturbance distributions
     independently from one another");
   - GemPy 1.0 example (independent along Z).
2. **One shared shift per surface (fully correlated within a group).** Stamm et al. 2019,
   Sect. 2.2.2 and Table 1:
   - "We assign the same base uncertainty to groups of points belonging to the same layer
     bottom surface by referring them to one shared distribution each";
   - σ grows with depth: 40, 60, 80, 100 m for the four layer bottoms ("Assuming an increase
     in uncertainty with depth");
   - an extra fault-offset variable is "shared by all layer interface points in the hanging
     wall": a left-skewed normal, so that the normal fault does not invert to a reverse fault.
3. **Trend shift plus a spatially correlated residual (industry practice, Roxar RMS; Bárbara
   et al. 2019, Sect. 3.3 and 5.4).** Each horizon = trend + residual:
   - the trend is shifted as a whole by a random coefficient. This is uncertainty of the
     depth conversion; it was 0.3 % of the depth in the study, "typically up to 10 % of the
     depth" by personal communication;
   - the residual is "a Gaussian random field with a mean of zero and standard deviation as
     specified by the user (Abrahamsen 1999)":
     - spherical variogram, horizontal range 500 m ("half of the reservoir width");
     - σ 4.2–6.54 m (constant case);
   - the residual is conditioned to the wells with Bayesian kriging: "The uncertainty drops to
     zero in the well locations [...] and gradually increases away from the wells according
     to the variogram settings";
   - variogram choice (Sect. 5.4): exponential for "erratic scenarios", Gaussian "produce
     smooth results", spherical "tend to represent realistic scenarios";
   - fault envelopes of 17.3–35.5 m (constant case), with Monte Carlo after Holden et al.
     (2003);
   - 200 realizations.
4. **Horizons as correlated Gaussian fields, faults as a parametric deformation:** Holden et
   al. (2003), "Stochastic Structural Modeling", Math. Geol. 35(8), 899–914 (from the abstract
   only: "horizons are modeled as correlated Gaussian fields"; the full text was not readable).
5. **Correlated along a borehole:** Pakyuz-Charrier et al. (2018), "Drillhole uncertainty
   propagation for three-dimensional geological modeling using Monte Carlo", Tectonophysics
   747–748, 16–39, perturbs drillhole paths and logs. **Not verified:** the full text was
   blocked (ScienceDirect and UWA return 403).
6. **Seismic structural uncertainty as vector fields with a variogram:** Thore et al. (2002),
   Geophysics 67(3), 840–852, DOI 10.1190/1.1484528. Known only from secondary sources: "each
   source as a field of vectors with its magnitude, direction, and correlation length
   expressed in terms of a variogram", and perturbation normal to the surface. The full text
   was not readable.

**Not readable** (bot protection or 403, and not in the Zotero library):
- Wellmann & Caumon (2018) review (HAL);
- the full Thore et al. 2002 paper;
- Pakyuz-Charrier et al. 2018 drillholes;
- the NR fault shape paper (Røe et al.).

## Inferences for WBGeo

- **Spread per axis:** horizontal (X and Y together) and vertical (Z) is the distinction used
  in practice. Z only = horizontal spread 0. Separate X and Y spreads cost little, but no
  source needs them.
- **One model covers all correlation levels:** each point's shift = a shared shift of its
  group + a spatially correlated residual, with covariance σ² · ρ(d / L) between the points of
  one group:
  - L → 0 gives independent points (MCUE);
  - L → ∞ gives one shift per group (Stamm et al.);
  - a finite L with a variogram gives the RMS residual.
- **Group:** by default the formation (all points of one surface), since the tables only have
  X, Y, Z and formation. Per borehole needs an optional column (not in our tables today).
- **Sampling is cheap:** the points of one group are few (tens to a few thousand), so a
  Cholesky factor of the n × n covariance is enough; no field on the grid is needed.
- **Shared shifts preserve shape and order better:** independent shifts with a large σ
  roughen the surfaces and break the stratigraphic order or leave fault blocks with too few
  points (the 10.5 % failures). One shift per surface changes depth and thickness but keeps
  the shape.
- **Not established in the literature, our own extension:**
  - correlation between groups (e.g. a common shift of all formations = depth conversion
    error, like the RMS trend);
  - conditioning to zero at "hard" points (wells in RMS);
  - correlated orientation perturbations.

## Decision (user, 2026-12-15)

- Horizontal + vertical spread is enough.
- Start with only two correlation options:
  - completely independent;
  - completely correlated per formation (all points of a formation shift by the same value).
- Spatially correlated shifts with a correlation length, and a common shift of all
  formations, come later.
- Implemented as `PositionSpread` (`core/uncertainty_components/uncertainty_tags.py`). The
  model 2 results are in the design plan (stage 2).
