# 008 | Unknown count with and without reference drift

    .venv/bin/python exp006/test_count.py
    .venv/bin/python exp006/count.py full --workers 6

Return results/008-full/008.zip. No new packages. Same checkpoint conventions as
007. Repeat to resume seeds. Use --out for a new environment. Quick runs only
one scene per count with two starts, so its scores are diagnostic only.

In 007 the 40 new scenes with 12 points and noise 1e-6 gave 36 joint successes
with a stable blank for every background. Under curvature a plane gave 15.
The blank cancels exactly because the simulated background is unchanged and the
same noise draws are reused across backgrounds. Here we also test 10% amplitude
drift of the reference relative to the measurement background.

120 balanced synthetic scenes, two noise levels, 12 positions and two tones.
Each scene is evaluated with stable blank subtraction, drifting blank subtraction
and plane subtraction without a reference. The first two have an extra noisy
observation. Same random errors across methods. One curved background family,
stationary independent spheres only. No coupling or changing source fields.

Candidates: empty, Al, Cu, Al+Al, Al+Cu, Cu+Cu. The same five randomized
starts are used for each nonempty hypothesis, for 18000 optimization attempts.
Generated centers are at least 30 mm apart. Two-body fits allow 24 mm minimum.
We minimize squared residual normalized by known noise variance plus
4 per sphere times log of independent real coordinates after projection.
This BIC-style penalty is a heuristic for nonlinear mixtures, not calibrated
posterior odds. Drift is deliberately unmodeled. The true count and metal are
withheld during fitting. Bounds, allowed metals and noise are known.

Read the predicted-count columns separately for each true count. Empty scenes
measure false positives. For nonempty scenes, match objects by minimum total
squared position error. metals_ok requires correct count and matched labels.
joint additionally requires every center within 1 mm. For empty scenes joint
means no false positives. Radius is fitted and recorded but not scored.
median_worst_mm excludes count mismatches and empty scenes. Incomplete means
at least one candidate configuration had no accepted start. Scores still show
the best available prediction. complete_joint treats incomplete comparisons
as failures. Use that conservative count as well as inspecting fits.csv.
