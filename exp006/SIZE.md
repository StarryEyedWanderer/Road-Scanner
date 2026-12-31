# 016–018 | How much did knowing the size help?

## 016 | Results

Each row pools 80 nonempty scenes across three layouts. The same scenes and noise draws recur across layouts, radii and noise scales. Each sphere has radius 4.509 mm. The array radius is measured from the scene origin. Exact means the correct metal multiset with every matched center within 1 mm.

| Radius | Noise SD | Count | Count and metals | Exact |
|---|---:|---:|---:|---:|
| 70 mm | 1e-7 | 240 | 240 | 240 |
| 70 mm | 1e-6 | 240 | 240 | 237 |
| 140 mm | 1e-7 | 240 | 240 | 183 |
| 140 mm | 1e-6 | 240 | 240 | 2 |
| 280 mm | 1e-7 | 240 | 240 | 0 |
| 280 mm | 1e-6 | 132 | 89 | 0 |

All 288 noise-only trials stayed empty. All count errors were undercounts. At least one model was unavailable in 134/1728 decisions and the true combination was unavailable in seven. At 140 mm and lower noise the opposed arrangement recovered 37/48 pairs exactly, compared with 27 for the cap and 24 for surround. This motivates using opposed receivers as a controlled test case. The best design for a vehicle remains open.

## 017 | Single-sphere alternatives

    .venv/bin/python exp006/ambiguity.py

Reproduce 48 noiseless pairs from 016 and fit one sphere of either metal, first fixing its radius and then allowing 2–9 mm. Use three starting positions. The distance in results/017.csv is the Euclidean norm of the 48 real signal differences divided by 1e-7. Divide by ten for 1e-6 noise. With independent equal Gaussian noise this is the separation in standard deviations along the direction connecting the two signal vectors. It is not an error rate. Local fits exhibit specific alternatives without guaranteeing global minima.

| Array radius | Median fixed separation at 1e-6 | Median free separation at 1e-6 |
|---|---:|---:|
| 70 mm | 229.04 | 99.26 |
| 140 mm | 26.87 | 7.20 |
| 280 mm | 3.30 | 0.82 |

At 280 mm all 48 fitted alternatives had separation below one at higher noise. Single-sphere radii were 5.43–5.86 mm. Counting may depend on the assumed size distribution.

## 018 | Blind fit with unknown size

    .venv/bin/python exp006/test_size.py
    .venv/bin/python exp006/size_fit.py full 6

Return results/018-full/018.zip. Use quick instead of full for a smoke test. Repeating the same command resumes checkpoints. No additional dependencies.

Use 12 opposed receivers with the same 016 positions, noise, spatial starts and metal candidates. Replay all 96 scenes at both noise levels and three array radii, estimating each radius independently in [2,9] mm. Repeat the 80 nonempty scenes with radii sampled uniformly from 3 to 8 mm. This gives 1,056 decisions. The fit penalty changes from three to four continuous parameters per object, and overlapping fits are rejected in addition to the previous 12 mm separation rule. These differences also affect model selection.

Compare replay with 016 and varied with replay separately. Report undercounts, false splits, missing candidates, material errors and matched center errors. The exact flag preserves the 016 criterion. Radius error is separate, using the assignment minimizing worst matched center error. The model assumes independent additive spheres in a uniform axial drive and ideal point receivers. It excludes interaction, shielding, motion and calibrated hardware noise.
