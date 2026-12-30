# Road Scanner | What information survives?

**Experiment 002** now uses [NGSolve and Netgen for a three-dimensional
eddy-current study](fem/README.md). Run `bash fem.sh full` and collect
`results/fem-full/fem-results.zip`. The earlier benchmark below is unchanged.

## Experiment 001 | Synthetic signal benchmark

Numerical experiments for a sub-2-meter observation window at 80 mph.
These are **synthetic material and signal tests**, with no measured vehicle data.
A finite observation window, a metal sheet and a background are studied separately.
This does not establish that an occupied vehicle can be imaged or that any device is safe.

## Run on Linux

Use Python 3.11 or 3.12 with pip and venv. From this repository:

    bash lab.sh full --workers 6

The wrapper creates a local .venv, installs requirements, runs the tests, then starts
the sweep. Set PYTHON=python3.12 if required. CPU only. Start with two workers on a
small laptop. Run one process per output directory. To test the setup, use
`bash lab.sh smoke`. For an already installed environment:

    .venv/bin/python run.py full --workers 6

Interrupt with Ctrl+C and repeat the same command to resume completed cases.
Worker count may change. For a different experiment size or after an update use
a new directory, for example:

    .venv/bin/python run.py full --workers 4 --n 2000 --seeds 3 --out results/pilot

The default full run has 210 cases. Each regular case uses 5,000 training examples
and two independent 5,000-example test splits. Ten seeds, five gaps, two noise
levels and two sheet conditions, plus ten negative controls. A seed reuses random
draws across conditions for paired comparisons. Smoke runs one case and one
control at 500 samples per split. Smoke scores are debugging aids only.
If sklearn reports a convergence warning retain that information with the results.

## Share the results

    cd results/full
    tar -czf ../../road-results.tar.gz REPORT.md manifest.json summary.csv physics.csv scores.csv location.csv

The short version is REPORT.md. The archive adds paired differences, uncertainties,
localization tails and the environment manifest. No raw examples are saved.
Reference smoke environment: CPython 3.12, NumPy 2.3.5, scikit-learn 1.8.0.
Exact scores may differ across software and hardware. Checkpoint files are local.

## What each comparison answers

* **Natural muons.** physics.csv pass rows assume one crossing per horizontal
  square cm per minute, independent arrivals, 300 square cm projected area, perfect
  acceptance and length / speed dwell. This estimates direct crossings, not useful
  paired tracks, required image counts or radiation dose. The geometric model
  neglects inclined tracks and edge effects. No artificial source is modeled.
* **Two frequencies.** A 500 Hz and 5 kHz pair is compared with each alone.
  dual_equal scales each amplitude by 1/sqrt(2) to keep total squared drive fixed.
  dual_extra retains both at unit amplitude. Neither convention guarantees a
  particular power consumption, field level or exposure. A favorable result only
  for dual_extra could reflect extra signal budget. Compare with BOTH single arms.
* **Motion and timing.** window rows fit constant in-phase and quadrature
  amplitudes over the whole pass at 50 ksample/s. A moving cosine envelope
  multiplies the low carrier. Infinity denotes a constant control. Low recovered
  is a signed coefficient, high leak is a magnitude. A near-zero fit can result
  from averaging. The original sidebands may still carry information.
* **Stand-off.** mode rows propagate a transverse spatial sinusoid through a
  2 mm layer with air on both sides, then an extra air gap. Air is the control.
  Steel proxies have fixed relative permeabilities 10 and 100 and conductivity
  6 MS/m. Actual permeability depends on frequency, field and material.
* **Magnetometer envelope.** sensor rows sweep hypothetical single-pole baseband
  bandwidths and one-sided white field-noise densities. A spatial pitch p crossing
  at speed v gives modulation v/p. Ideal DC averaging noise is ASD/sqrt(2T).
  These are separate checks. DC averaging cannot retain arbitrary modulation.
  No row is a specification of a real atomic, fluxgate or coil instrument.
* **Background subtraction.** scores.csv compares raw, linear and neural
  reference subtraction with exact removal of simulated background. A fixed
  logistic model reads the resulting channels. The MLP predicts the measurement
  vector from two noisy nuisance monitors without seeing the class or clean target.
  Shifted tests change the nuisance mixing and strength and increase sheet variation
  when a sheet is present. A drop cannot be ascribed solely to one change.
* **Localization.** location.csv uses a different supervised network to estimate a
  single translation in [-250,250] mm from both channels and monitors. Its target
  is known and only moves along one axis. Compare MAE, 95th percentile absolute error
  and fraction within 10 mm to a linear regressor, center guess (expected 125 mm MAE)
  and matched template grid with exact background subtraction. These are not 3D
  positioning errors. There is no moving envelope in this experiment.

## Physical model and limits

For a planar Fourier component of pitch p, k = 2 pi / p. A homogeneous slab
of thickness h has q² = k² + i omega mu sigma in the quasistatic approximation.
Match tangential vector potential and its normal derivative divided by permeability
at each face. With a = q/(relative permeability * k), the transmitted amplitude is

    T = 4 a exp(-q h) / [(1+a)^2 - (1-a)^2 exp(-2 q h)]

The extra gap d multiplies T by exp(-k d). The tests check the no-wall and
air limits and independently solve the boundary equations. This is **one-way**
propagation of a prescribed field. It excludes excitation-path losses, finite
edges, metal seams, multiple objects and realistic coil geometry. A mode pitch
is not a minimum detectable object size. A small object can have broad modes.

bench.py assumes direct access to six complex spatial modes per frequency.
Two synthetic coupon classes differ in a first-order eddy response iwt/(1+iwt)
and symmetric lobe spacing. Amplitude, time constant, sheet thickness and distance
vary. The nuisance source is partly nonlinear by design. Noise is dimensionless
per quadrature, independent after demodulation and unrelated to sensor-row fT
values. No physical calibration connects these units. The null removes all
class dependence. Individual null AUCs fluctuate around 0.5.
The classification and location trials assume already separated modes and tones.
They are optimistic information probes, **not an end-to-end 80 mph simulation**.

## Reading the results

summary.csv reports across-seed mean AUC, accuracy, residual RMS and paired
AUC changes against low, high and raw with seed standard errors. AUC 0.5 is chance.
The clean comparator knows the nuisance exactly but uses the same finite classifier.
Check null results before interpreting any improvement. Look for benefits that
survive both background regimes and multiple gaps. Avoid selecting a winner from
one seed or treating correlated rows as independent. If clean results collapse,
first test the assumed field and noise model. If clean holds up but learned
subtraction fails, test reference stability and background diversity.
Next validation requires measured spectra and repeatability on known, unoccupied
material samples with independently held-out fixtures.

## Sources and scope

- [Particle Data Group, cosmic rays](https://pdg.lbl.gov/2021/reviews/rpp2021-rev-cosmic-rays.pdf)
- [IAEA, muon imaging](https://www-pub.iaea.org/MTCD/Publications/PDF/TE-2012web.pdf)
- [Laser muon production proof of principle](https://www.nature.com/articles/s41567-025-02872-2)
- [Multifrequency MIT and calibration](https://pubmed.ncbi.nlm.nih.gov/16636418/)
- [Induction through metal using an atomic magnetometer](https://pubmed.ncbi.nlm.nih.gov/28789280/)
- [Fluxgate induction experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC9416379/)
- [MIT spectroscopy in metals](https://www.mdpi.com/1996-1944/13/11/2639)

These sources motivate the comparisons. The numerical benchmark, chosen frequencies,
noise levels and synthetic classes are illustrative and do not reproduce those studies.
