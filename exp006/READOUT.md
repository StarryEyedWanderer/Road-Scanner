# 022–024 | Equal volume and receiver channels

## 022 | Matched comparisons

A comparison passes when both the single and the pair have the correct count and metal combination. Each cell is out of 48 placements. The diameter is for each member of the pair. The larger single has the same total volume. Noise is normalized per real and imaginary component.

| Frequencies (Hz) | 12 mm low | 16 mm low | 12 mm high | 16 mm high |
|---|---:|---:|---:|---:|
| 125 and 1250 | 43 | 48 | 0 | 22 |
| 500 and 5000 | 48 | 48 | 0 | 29 |
| 1000 and 10000 | 48 | 48 | 3 | 21 |

Across all 1152 decisions, 127 lacked at least one candidate fit. The truth was available in every decision. All 576 singles were counted correctly. At higher noise (1e-6), one of 96 mixed pair decisions recovered the correct labels. The other 95 became 92 aluminum and three copper singles. At lower noise (1e-7), 91/96 mixed pairs passed. Only 16 distinct mixed placements were reused across size, band and noise. At 16 mm and high noise, every mixed pair gave total volume within 10 percent even though 47/48 had the wrong composition. Only two pair decisions across all conditions also placed both correctly labeled centers within 1 mm.

## 023 | Are transverse components informative?

    .venv/bin/python exp006/vector.py

Fit one alternative sphere of either metal to each noiseless 022 mixed pair at 500 and 5000 Hz. The Euclidean difference over complex readings divided by 1e-6 measures separation in noise standard deviations along the difference direction. A local solution demonstrates an alternative. It does not certify a global minimum or predict accuracy. Output goes to results/023.csv.

| Receiver model | Median separation at 12 mm | At 16 mm |
|---|---:|---:|
| Axial only | 0.655 | 1.673 |
| Three axes with signal divided by sqrt(3) | 0.596 | 1.506 |
| Three axes at full sensitivity each | 1.032 | 2.609 |

All cases retain one axial excitation. The shared mode represents a hypothetical per-channel sensitivity cost equivalent to tripling noise variance. It is not a measured power or cost model.

## 024 | New positions and noisy blind fits

    .venv/bin/python exp006/test_vector.py
    .venv/bin/python exp006/readout.py full 6

Return results/024-full/024.zip. Replace full with quick for a 96-decision smoke run. Resume with the same command. No prior archive is required.

Use 48 fresh placement roots, two sizes, a matched single and pair, two normalized noise levels (3e-7 and 1e-6) and four modes for 1536 paired decisions. Keep the opposed 280 mm array radius and 500/5000 Hz. Compare the three modes above against quiet axial readout with SD divided by sqrt(3), an ideal averaging benchmark. Random draws are paired within each placement. The estimator sees only the fields, receiver model and noise scale.

The primary scores keep the 022 complexity penalty of 4 ln(48) per object for all modes. The bic_pred column also rescales the penalty using the number of real observations, 144 for vector and shared. Report matched success, single splits, mixed merges and missing alternatives separately. These simulations assume isolated additive spheres, one uniform axial drive, independent white noise and no motion or shielding. The 024 test does not establish hardware performance.
