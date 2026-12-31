# Counting and separating pairs

## 012 | Verified results

All 192 counts were correct on the full synthetic run, including 64 empty noise-only trials. Of 64 singles, 63 had the right label and 60 also fell within 1 mm. The four misses were edge-on L samples at higher noise. Among 64 pairs, 53 had the right unordered metal combination, 51 had both shape/metal labels, and 20 also placed both centers within 1 mm with the labels assigned correctly. Exact pair recovery was 14/32 at lower noise and 6/32 at higher noise. Of the 36 pair trials without a sphere, only six passed. In 95/192 decisions at least one candidate combination lacked a feasible fit.

Only four position pairs were used. Noise levels share draws. The signals sum isolated samples, so these tests exclude coupling. Counts, labels, positions and missing candidate fits must be assessed separately.

## 013 | What moves the estimated centers?

    .venv/bin/python exp006/test_paircheck.py
    .venv/bin/python exp006/paircheck.py results/010-full/010.zip results/012-full/012.zip

The diagnostic supplies both true labels and initializes at both true positions. It then lets the least-squares solver move the centers. The success criterion is at most 1 mm displacement for each. Output is results/013.csv.

| Forward fields / fitting model | Lower noise | Higher noise |
|---|---:|---:|
| Matched axial dipoles with noise | 32/32 | 16/32 |
| FEM mixture with axial dipoles | 15/32 | 6/32 |
| FEM mixture with dipoles and quadrupoles | 26/32 | 12/32 |

With noise removed, the axial fit on the FEM mixtures passed 17/32 distinct cases. The two clean columns would use the same signals with different objective scaling. Only four noisy truth-started axial fits beat the original blind score by over 0.001. A lower score need not imply better localization. These are local diagnostics, not bounds on blind accuracy.

## 014 | Blind comparison

    .venv/bin/python exp006/multipole.py results/010-full/010.zip 6

Return results/014-full/014.zip. Append quick for a six-decision smoke run. Repeat the same command to resume. No new FEM solves. The original 012 script stays unchanged for reproducibility.

For each label and tone, use the two training positions to fit three dipole coefficients and five independent gradient terms by complex least squares. Freeze these coefficients before fitting the other two positions. Repeat the same scenes, noise, starts, center constraints and score as 012. The solver sees neither count nor true positions. The true_missing flag records whether the correct combination was unavailable after optimization. Compare exact gains and losses per scene alongside false splits and misses. This comparison reuses the development cases. Independent new geometries are still needed to test generalization.
