# 018–020 | Inventory when object size is unknown

## 018 | Same fields, different assumptions

The full 018 archive contained 1,056 unique decisions. The 96 blank trials stayed empty. There were 99 decisions with at least one unavailable model and two with the truth unavailable. Replay uses 016's opposed layout, exact same centers, fixed 9.018 mm diameter targets and matched noise. In 018 each fit independently estimates each radius, pays for that extra parameter and rejects overlapping spheres. In the varied arm the true diameters are 6–16 mm.

| Array radius | Noise SD | 016 count | 018 replay count | 018 varied count | Varied count and metal | Varied centers also within 1 mm |
|---|---:|---:|---:|---:|---:|---:|
| 70 mm | 1e-7 | 80 | 80 | 80 | 80 | 79 |
| 70 mm | 1e-6 | 80 | 80 | 80 | 80 | 68 |
| 140 mm | 1e-7 | 80 | 80 | 80 | 80 | 58 |
| 140 mm | 1e-6 | 80 | 70 | 73 | 71 | 10 |
| 280 mm | 1e-7 | 80 | 64 | 73 | 72 | 2 |
| 280 mm | 1e-6 | 52 | 16 | 26 | 18 | 0 |

Each row has 32 singles and 48 pairs. At 280 mm and high noise, 016 counted 28/48 pairs correctly. Replay collapsed all 48 to one object. All 158 count errors across 018 were undercounts.

## 019 | Volume and selection diagnostics

    .venv/bin/python exp006/volume.py results/018-full/018.zip

The output results/019.csv measures absolute total sphere volume error and the sum of absolute aluminum and copper volume errors, each divided by true total volume. Swapping metals can preserve total volume while corrupting composition. These quantities do not measure monetary value or mass. In the 158 count failures, 81 total volumes and 23 metal-specific inventories met a 10% error limit. For varied targets at 140 mm and high noise, 74/80 met the total volume criterion and 69/80 met the composition criterion. At 280 mm these fell to 43 and 28.

The score adds 4 ln(48) per object to normalized squared residual. At 280 mm and higher noise the median residual improvement for replay pairs was 1.83, below the 15.48 penalty. Rescoring these saved candidate fits with no penalty recovered 46/48 pairs but split 24/32 singles. Removing the penalty favors overfitting. These comparisons reuse the original optimized candidates and cannot recover unavailable fits.

## 020 | Size and false splits

    .venv/bin/python exp006/test_scale.py
    .venv/bin/python exp006/scale.py full 6

Return results/020-full/020.zip. Repeat to resume. Replace full with quick for a smoke run. No previous archive required.

112 new scene roots include 16 blanks, 48 singles and 48 pairs. Keep the same centers, materials, noise draws and starts across array radii 140/280 mm, normalized noise SD 1e-7/1e-6 and diameters 6/9/12/16 mm. Blanks run once per radius and noise condition. Total 1,600 decisions. Pairs have equal true diameters and 32 mm separation. The solver gets neither fact. Compare count, half_count and raw_count for original, half and zero complexity penalty. Positions, volume errors and material choices refer to the original penalty only. Report blank false alarms, single splits, pair merges and unavailable fits separately. Repeated measures are paired.

These experiments use two additive sphere responses at most, a uniform drive, ideal exposed targets, fixed frequencies and synthetic noise. They cannot establish practical vehicle scanning range or a universal minimum size.
