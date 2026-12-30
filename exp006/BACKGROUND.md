# 007 | Does background correction preserve location?

From the repo root with the experiment 006 environment:

    .venv/bin/python exp006/test_background.py
    .venv/bin/python exp006/background.py full --workers 6

Return results/007-full/007.zip. Rerun to resume complete seeds, or use --out
with a fresh directory for changed code. Quick mode is a four-seed plumbing
check. The full run uses 80 scenes x 2 position counts x 4 backgrounds x
2 noise levels x 4 corrections = 5,120 paired comparisons, eight optimizer
starts each across two metal hypotheses. Use the same Python environment as 006.

## Why

The 006 full run with 12 positions, both tones and normalized noise 1e-6
identified 40/40 metals on the gradient test but only 6/40 positions within
1 mm. With zero added background, the corresponding scores were 40/40
and 34/40. These are synthetic paired trials, not hardware accuracy.

## Controls and readout

Seeds 0-39 replay the original samples and noise. Seeds 40-79 are new.
The two-tone model, optimizer bounds, 8 and 12 point layouts and noise draw
order stay fixed. Clean and old reproduce the zero-gradient and fixed x-gradient
conditions. Rotated adds an intercept and random slope direction. Curved adds
a quadratic term. No background includes sample-background electromagnetic
coupling. This tests additive bias alone.

* raw fits the sphere without a correction.
* x fits away one known spatial direction per complex channel.
* plane removes constant, x and y components from both prediction and data.
  This can also discard real position information. It has no quadratic term.
* blank subtracts an independent noisy empty reading under the same background.
  It assumes no drift and adds noise. It uses another reading, so this is a
  calibration reference with extra data, not an equal-budget competitor.

Judge each correction on new scenes first. Joint success means correct metal
and Euclidean position error at most 1 mm with successful optimization. The
1 mm cutoff is a research target. Wins/losses are paired changes in joint
success against raw. Ties count as failures. Median and p95 exclude ties and
failed fits. For each condition compare gains on rotated and curved fields
with losses on clean scenes. Individual rows from the same seed are correlated.
A two-material forced choice cannot reject an unfamiliar material.
