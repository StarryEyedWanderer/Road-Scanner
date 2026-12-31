# 009 | Counting with imperfect assumptions

Use the environment for 008, from the repo root.

    .venv/bin/python exp006/test_robust.py
    .venv/bin/python exp006/robust.py full --workers 6

Return results/009-full/009.zip. No new installation. Rerun to resume
completed scenes or use --out for a new directory. Quick uses only 0, 1,
and 89 at the higher noise level. It checks plumbing, not performance.

008's stable baseline got all 120 counts at either noise level. Its plane
correction gave false positives on every empty scene. The high-noise stable
case had correct count, matched metals and worst location error <=1 mm in
18/40 two-body scenes. Scene 89 repeatedly misassigned the metals. Reversing
the initial positions moved the optimizer into a different basin. Since that
case motivated the change, judge generalization on the new seeds first.

## Paired comparisons

* 0 through 119 repeat the original scenes. 120 through 239 are held out.
  Each has 12 points, two frequencies and two noise levels. Use the same
  simulated noise across methods. The two noise levels are not independent.
* Original uses the five starts from 008. Paired takes the best score over
  those starts plus exchanging their two position/radius blocks. It also
  gives single objects five extra starts. Compare overall improvement, not
  a pure order effect at equal compute. 104,000 nonlinear attempts total.
* Stable uses the unchanging noisy reference. Interaction replaces the
  two independent spheres with the self-consistent point-dipole response
  in the data generator only, using the same reference. The fit still assumes
  independence. This measures model mismatch. The dipole approximation omits
  higher multipoles and concerns only separated nonmagnetic spheres.
* Plane removes a constant and x,y slopes. Quadratic also removes x², xy, y².
  Both face the same curved background. Cubic_leak adds a cubic residual
  outside the fitted quadratic model. The projection acts on data and
  predictions and removes object information along with the background.
* The optional empty gate keeps the empty hypothesis when its projected
  squared residual divided by noise variance is below the 99th percentile
  of chi-square with four times the projection rank degrees of freedom.
  Otherwise retain the original winner. Gated columns score this alternative
  separately. The nominal 1% tail requires known independent Gaussian noise
  and exact background cancellation. Do not expect this guarantee under
  unmodeled curvature or real drift. Check missed detections alongside
  reduced false positives.

## Interpretation

Read predicted counts by true count. Full success (joint) requires the count,
all spatially matched metals, and all centers within 1 mm, or an empty answer
in an empty scene. Complete means all six candidate configurations supplied
an accepted fit. Missing candidates can bias model comparisons. Complete_joint
counts any incomplete comparison as a failure. Median worst-position error
excludes count mistakes and empty scenes. The maximum output count is two.
Scores are synthetic and do not establish performance on real objects.
