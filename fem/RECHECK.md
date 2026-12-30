# 002b | Can plate drift be separated from a change of metal?

From the repo root after Experiment 002, use the existing NGSolve environment.

    .venv-fem/bin/python fem/drift.py results/fem-full/fem-results.zip
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-fem/bin/python fem/recheck.py

The first command prints a diagnostic CSV from the existing archive. The second
runs 40 sequential solves, checkpoints under results/fem-recheck and writes
results/fem-recheck/recheck.zip. Repeat the same command to resume.
The pipeline test uses synthetic values in place of the solver.

    .venv-fem/bin/python fem/test_recheck.py

The diagnostic uses the medium grid from 002. Each complex measurement supplies
two real coordinates. Divide each tone by sqrt(number of tones) so that the sum
of squared incident amplitudes stays fixed. This assumes equal independent
receiver noise per coordinate and says nothing about electrical power.
The raw decision axis joins nominal Al to nominal Cu. Estimate one drift
direction from the two blank-plate responses at +/-5% conductivity. Project
the decision axis perpendicular to it and normalize. Both decision planes go
through the nominal midpoint. Retained is the fraction of nominal separation
left after projection. Margin is the minimum signed perpendicular distance
of the sample responses to the plane in normalized field units. Positive means
correct side at every tested point, before noise. A larger margin tolerates
more additive error under the stated assumptions.

The diagnostic checks the nominal and +/-5% endpoints. The new study uses
previously untested +/-2.5% conductivities for both sample metals. It calibrates
separately at each known gap and mesh. This is interpolation in one simulated
parameter. It does not test new shapes or unknown positions. No physical
receiver or field strength is assumed.

In margins.csv compare fine and medium projected margins directly.
mesh_change and domain_change are maximum relative changes of the nominal
complex Cu-Al contrast across included tones vs the fine grid, using the
medium grid or enlarged outer radius respectively. They are shared diagnostics
for the two mesh rows. This tests domain dependence on a finer grid than 002.
It cannot certify convergence of the 5 kHz channel. If those changes exceed
5% and 2% respectively, or margins change sign with refinement, keep the
affected results provisional. A wider domain also remeshes the interior.
