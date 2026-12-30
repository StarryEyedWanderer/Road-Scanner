# 006 | How many measurements tell us something new?

From the repo root, use the NumPy and SciPy environment from experiment 001.

    .venv/bin/python exp006/test_models.py
    .venv/bin/python exp006/benchmark.py full --workers 6

For a setup check, replace full with quick. No GPU or new package is needed.
If that environment is missing, create it with python3 -m venv .venv and
install with .venv/bin/python -m pip install numpy scipy.
Return results/006-full/006.zip. Use Ctrl+C and rerun the same command to
reuse completed seeds. Each seed is a separate checkpoint. Only one driver
per output directory. For a different even --seeds count or updated code,
select a fresh directory with --out results/006-repeat. Full uses 40 paired
scenes, 160 conditions per scene, two candidate materials and four starting
points per candidate, for 51,200 bounded optimizations. Quick has two seeds
and two starts, for plumbing only. No accuracy claims from the quick fits.

## Findings from the deterministic runs

* With an isolated, nonmagnetic sphere, known gain and unknown 3D location,
  radius and conductivity, three mixed points never reached rank five.
  Four did in 200/200 scenes, at either one or two tones.
* For two independent spheres, four points and two tones reached rank ten
  in 200/200 scenes. One tone required five of the tested points. Even
  full rank can be fragile. The median smallest/largest singular value ratio
  at five points was 0.000046 at one tone and 0.000746 at two.
* One drive direction and an unknown complex symmetric tensor at a known
  position give at most six of twelve independent real coefficients in this
  model. Two drives gave ten and three gave twelve with sufficient positions.
  These are tensor coefficients, not the shape or a unique orientation.
* A line cannot discriminate a reflected pair of spheres from a single
  volume-matched sphere with rescaled conductivity in this independent dipole
  approximation. At eight tones and 16 points the relative residual was
  below 1e-12. Four mixed points gave 25% relative difference. Coupled
  currents in real objects may break this example.
* If gain is arbitrary, scaling radius by k, conductivity by 1/k² and gain by
  1/k³ gives the same response at every point and frequency. Our explicit
  Cu/Al example needs a gain factor of about 3.53, not the 10% error in
  the practical sweep. Bounded gain changes the problem.
* For the centered concentric shell all external axial readings are multiples
  of 1/d³. For five unknowns, two tones gave rank four and four gave five
  regardless of adding receivers. Only 1, 2, 4 and 8 tones were tested.
* In one 0.75 m, 80 mph synthetic pass at 50 ksample/s the singular value
  ratio was 0.059 for the waveform and 0.00060 for one whole-pass complex
  average per tone. Different data reductions have different noise covariance.
  This ratio alone cannot establish accuracy, bandwidth or safe operation.

## Interpretation and outputs

A measurement is one complex response per position, drive and frequency.
Two real numbers need not correspond to two independent constraints.
The Jacobian measures first-order variation. Rank uses a relative cutoff
of 1e-7 and dimensionless increments with physical scales in models.py.
The smallest/largest ratio depends on those scales. A zero ratio is reported
for deficient rank. Full rank applies locally, within a chosen model and object
count. It is neither a global uniqueness test nor proof of real detectability.

* rank.csv covers A axial motion-free sphere, B unknown xyz, C known-location
  tensor, D two spheres, E unknown spatially constant complex offset per tone
  or unknown real gain. Coordinate units are mm, MS/m and Hz. A uniform z
  field drives spheres. Output is secondary z field divided by incident field.
  Two-tone cases use 500 and 5,000 Hz. Mixed points are nested, line points
  span a fixed width. These synthetic coordinates are benchmarks.
* random.csv tests B and D across 200 random geometries in full mode (12 quick).
  Two objects have centers at least 30 mm apart, radii 3 to 6 mm.
  Sphere responses superpose without multiple scattering. Cases are paired
  across designs. Neither object counting accuracy nor simultaneous inversion
  of two objects is measured by this rank test.
* collisions.csv gives exact-model counterexamples. The single-object
  comparison for count has radius 5 times the cube root of 2 mm and
  conductivity 50 divided by 2^(2/3) MS/m. The two equal objects have radius
  5 mm, conductivity 50 MS/m and opposite y coordinates. Reflection preserves
  axial response on the x line. Total volume and frequency dependence match.
* coated.csv varies core radius, core conductivity, wall conductivity, thickness
  and cavity radius in that order. The centered shell is a separate exact
  uniform-field calculation in the quasistatic model. Tests cover zero wall
  thickness and homogeneous continuous metal. See ../fem/SHELL.md for equations.
* F, fits.csv and summary.csv compare nearest fitted residual for a single
  unknown sphere under each metal hypothesis. Truth is balanced across seeds.
  Noise is independent Gaussian per real component in normalized field units.
  The same random scene and underlying noise draws are reused across settings.
  Equal total squared drive is split across tones. Adding points adds observations
  without a cost penalty. Clean means no nuisance, not necessarily no noise.
  Offset is removed by centering. The gain and linear spatial background are
  unmodeled stress cases. Residual ties within 1e-12 are scored as incorrect,
  and excluded from summary median position error. A failure flags an optimizer
  limit for either winning start per metal. Inspect failures before interpreting
  accuracy. Synthetic data and inference share the same physics, except for
  deliberate mismatches. Do not translate these scores into real-world accuracy.
* G, time.csv assumes instantaneous static response at each moving position,
  constant known speed, simultaneous tones and ideal point samples. No eddy
  current memory, mechanical vibration, shielding, electronic filtering or
  noise is included. Rows at or below twice the highest carrier rate are
  aliasing controls. Passing that check does not rule out sideband aliasing.
* manifest.json records software versions and the experiment source hash.

## Research basis

[Ledger et al., spectral signatures and invariants](https://doi.org/10.1002/nme.6688)
motivates testing multiple frequencies and tensor ambiguity.
[Multiple-object asymptotics](https://doi.org/10.1002/mma.5387) motivates the
small, separated inclusion assumption and the need to revisit coupling.
[Fluxgate experimental comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC9416379/)
illustrates why stand-off and off-axis position matter.
[Local and global identification](https://pmc.ncbi.nlm.nih.gov/articles/PMC3137515/)
explains why local tests must be complemented by distinct-solution searches.
The numbers above are our own simulations, not replications of those papers.
