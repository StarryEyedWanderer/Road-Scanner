# Shape mismatch and the counting test

## 010 | What failed

The uploaded full run had 24 solves and 256 decisions. Sphere controls passed count and material 64/64 and added center accuracy within 1 mm in 61/64. For single FEM targets, 140/192 split into two predictions, 36 were assigned the wrong metal as singletons and 16 had correct count and metal. None passed all three criteria. Even with all alternatives available, 54/71 split. The relative medium-to-fine complex field change ranged from 0.21% to 1.33%. Numerical bias remains possible.

## 011 | Can a small catalog explain the signal?

    .venv/bin/python exp006/catalog.py results/010-full/010.zip

For each held-out position, fit an effective complex axial dipole response per tone at the other three positions using medium mesh fields. Average those coefficients per label. Predict position continuously from fine mesh fields with 010 noise, first allowing arbitrary complex coefficients, then fitting each of eight fixed signatures from that starting point. The sphere control is analytic throughout. Output goes to results/011.csv.

| Single sample | Exact at lower noise | Exact at higher noise |
|---|---:|---:|
| Sphere | 32/32 | 32/32 |
| Block | 32/32 | 32/32 |
| Flat L | 32/32 | 32/32 |
| Edge-on L | 32/32 | 25/32 |

Exact means the right shape/orientation class, right metal and center within 1 mm. Among 192 FEM trials, 190 labels were correct and 185 met the full criterion. Median error was 0.229 mm. Two edge-on copper samples were called aluminum spheres. Large low-noise residuals remain even for correct labels.

The estimator knows one object is present and sees the same size, orientation and material combinations in training. Changing these assumptions along with the model precludes a direct accuracy comparison with 010. Four positions and repeated paired noise draws do not establish generalization to new objects.

## 012 | Remove the known count

    .venv/bin/python exp006/blind.py results/010-full/010.zip 6

Append quick for a six-decision smoke test. Full mode checkpoints 96 batches and writes results/012-full/012.zip. Identical reruns resume. No new FEM solves.

In each fold, train on two positions and reserve two separated by at least 24 mm. Fit zero, one or two objects without supplying their coordinates or count. Use the same catalog for all counts in a fold. Each nonempty combination gets six starts. Rank by normalized squared residual plus 3 log(48) per center. This heuristic omits a discrete catalog penalty. Check empty false alarms, single splits, pair misses and exact matches separately. The missing column counts candidate combinations without a feasible fit. Inspect failures before interpreting the selected count.

Pair fields are sums of isolated signals without mutual coupling. Empty scenes are Gaussian noise only. Geometry is static and exposed. The 192 decisions reuse a small field library. This isolates counting under favorable conditions and cannot establish hardware performance.
