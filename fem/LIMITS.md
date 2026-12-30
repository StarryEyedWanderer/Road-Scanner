# Experiment 004 | Four limits on magnetic measurements

Run from the repository root on the environments used for 001 and 002.

    .venv/bin/python fem/test_limits.py
    .venv/bin/python fem/limits.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-fem/bin/python fem/shapes.py

The first two commands need NumPy and SciPy only. The third uses the existing
NGSolve environment. It runs six stationary solves sequentially. Reference
CSVs from these commands are under fem/results004. Reruns write results/limits/
and results/shapes.csv. The independent tests cover loop quadrature, the
dipole reference, hollow limits, spatial degeneracy and white noise integration.

Optional larger validation on the compute host (36 solves in total):

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-fem/bin/python fem/shapes.py --levels 3 --both --out results/shapes-full.csv

That run also covers Cu and 5 kHz. It flushes each solve but starts over if
rerun. Compare complex changes from medium to fine before trusting high-frequency
output. The 36-solve extension has not been run here.

## 1. Geometry

Use the closed shell from [003](SHELL.md). Here d is distance from the center
to the shared plane of the transmitter and receiver, not shell clearance.
Transmit moment stays fixed. The receiver reports the disk-average of Bz, not
total flux. In this model radius zero is the point limit. Source and receiver
are coaxial. Only the scattered signal is included.

For degree l, replace each point coupling with its circular-loop factor
c^(l+2) P'_l(c) / P'_l(1), where c=d/sqrt(d²+R²). This follows by averaging
the axial irregular harmonic over the disk and applying reciprocity on transmit.
The code evaluates the derivative using Gegenbauer polynomials. The dipole
term gives c³, also consistent with the on-axis circular loop formula.
For a small sphere that term dominates. Identical finite loops therefore
give approximately (d²+R²)^(-3), approaching d^(-6) for d much larger than R.
The exponent column is the positive finite-difference slope of log loss.
At 500 Hz moving 5 to 50 cm reduces point contrast about a millionfold,
but only 111-fold with two 25 cm radius loops. The latter start far weaker
and finish at 51% of point contrast. Equal moment does not imply equal power,
noise, voltage or permissible fields. There is no absolute performance ranking.

## 2. Sensor limits

For two unknown sinusoidal quadratures in one-sided white field noise N,
the worse principal-axis standard deviation equals
N / sqrt(T (1 - abs(sinc(2 f T)))) using normalized sinc. This is a least
squares bound with known frequency and constant envelope. The DC average
formula in 001 estimated a different quantity. No field model is calibrated
to these noise units. A spatial sinusoid at pitch p under translation has
modulation v/p. The two ideal sideband frequencies are listed in sensors.csv.
Actual response depends on the spectrum, phase drift and filtering. A finite
pass broadens the lines. This does not predict product resolution.

Published examples for context, not interchangeable inputs:

* [Twinleaf OMG measurement](https://magnetometry.org/wp-content/uploads/sites/25/2020/09/Jaufenthaler.pdf)
  reports about 300 fT/sqrt(Hz) at 500 Hz in a shielded room. The cited
  1 ksample/s mode puts 500 Hz at Nyquist. Do not assume both quadratures
  are observable with that sampling mode. Our 300 row is a hypothetical
  continuous broadband receiver with that white noise level.
* [QuSpin QZFM](https://quspin.com/products-qzfm/) quotes its typical
  noise over 3 to 100 Hz. Do not extrapolate to either carrier.
* [LEMI](https://lemisensors.com/?page_id=130) lists 1 to 70000 Hz for
  LEMI-118 and a 5 fT/sqrt(Hz) ceiling at 10 kHz. That point does not
  supply a 500 Hz or 5 kHz noise spectrum.
* [TI DRV425](https://www.ti.com/lit/ds/symlink/drv425.pdf) quotes a
  typical 1.5 nT/sqrt(Hz) at 1 kHz. This is a different instrument class.

## 3. Spatial ambiguity

Compare the normalized axial-field profile of two equal vertical ideal
dipoles separated along x to a single centered dipole. Fit overall amplitude
and optionally depth in [0.5d, 2d]. Each 1 m line is sampled at 1001 points.
Cross adds a perpendicular line. Both profiles are normalized jointly before
computing relative least-squares residual. The result is the fraction of
the profile unexplained by the fitted single source. It is neither a probability
nor a hard resolution limit. The cross comparison uses extra samples. No
wall, noise, finite receiver footprint or lateral position uncertainty is
included. At 1 m for a 5 cm pair, this residual is 0.00384% on one line
and 0.0471% on two lines. More views help while leaving a very small discrepancy.

## 4. Shape tests

sizes.csv uses the exact degree-one radial solution in a uniform axial field
for unshielded spheres and hollow shells with the receiver 10 cm from center.
Compare each hollow sample with its solid counterpart of equal outer radius.
Complex change includes phase. At 20 mm radius, removing 51.2% of aluminum
from the center changes the response by 10.15% at 500 Hz but 0.0934% at 5 kHz.

shapes.csv uses the independent 3D solver of [002](README.md) with no plate,
unit uniform excitation and 384 cubic mm of aluminum in each sample. The
8 x 8 x 6 mm block and two orientations of a 12 mm L have equal volume and
centroid. At 62 mm center distance the flat L magnitude is 1.144 times the
block and 3.181 times the edge-on L. Maximum complex relative change between
the two meshes over all five distances was 1.14% or less. Two meshes alone do
not certify convergence. This is a shape comparison, not a through-wall test.

## Decision

For these samples, separate composition, pose and geometry before interpreting
amplitude. Absolute sensor feasibility still requires a measured background
spectrum and receiver response under excitation. These four experiments are
separate controlled calculations. They do not simulate a moving vehicle.
