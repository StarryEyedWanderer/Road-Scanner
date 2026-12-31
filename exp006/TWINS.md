# 020–022 | How much does the size limit affect counting?

## 020 | Size sweep

Each cell below gives detections / correct counts / correct counts with metals / those also localized within 1 mm. Each denominator is 96 nonempty trials, split evenly between singles and pairs. Detection means at least one prediction. A pair localized correctly requires a metal-preserving assignment with both center errors at most 1 mm.

| Array radius and normalized noise | 6 mm | 9 mm | 12 mm | 16 mm |
|---|---|---|---|---|
| 140 mm, 1e-7 | 96/96/96/4 | 96/96/96/80 | 96/96/96/95 | 96/96/96/96 |
| 140 mm, 1e-6 | 94/46/36/0 | 96/92/92/0 | 96/96/96/13 | 96/96/96/66 |
| 280 mm, 1e-7 | 96/48/38/0 | 96/83/83/0 | 96/95/95/3 | 96/96/96/29 |
| 280 mm, 1e-6 | 1/0/0/0 | 73/25/17/0 | 96/48/43/0 | 96/96/93/0 |

At 280 mm and higher noise the 10% total volume test passed 0, 30, 59 and 94 trials respectively. The separate aluminum and copper volume error test passed 0, 16, 37 and 88. There were 163 decisions with missing alternatives and 13 without the true combination. Results repeat scene roots across conditions.

| Penalty | Blank false positives / 64 | Single splits / 768 | Pair counts correct / 768 | All counts correct / 1600 |
|---|---:|---:|---:|---:|
| Original | 0 | 0 | 510 | 1269 |
| Half | 1 | 58 | 549 | 1274 |
| None | 31 | 481 | 747 | 1062 |

## 021 | Expand the single-object alternatives

    .venv/bin/python exp006/capcheck.py results/020-full/020.zip

For the 16 mm, 280 mm, high-noise subset, reconstruct original observations, verify the blank residual, and keep all saved candidates. Add fits for individual spheres with radii 9–14 mm. This isolates the effect of allowing larger single alternatives. Pair bounds stay unchanged. Results go to results/021.csv.

Two 16 mm spheres equal one 20.16 mm sphere by volume. The previous 18 mm maximum diameter excluded this alternative. After expansion all 48 true singles remained singles, while only 31/48 pairs remained pairs. All 16 mixed pairs and one aluminum pair merged. The original sweep therefore cannot establish a reliable minimum size.

## 022 | Fresh equal-volume challenge

    .venv/bin/python exp006/test_twins.py
    .venv/bin/python exp006/twins.py full 6

Return results/022-full/022.zip. Replace full with quick to check three scene roots. Rerun to resume. No previous archive needed.

For each of 48 placements compare two spheres spaced 32 mm apart with one sphere of equal total volume at the midpoint. Pair diameters are 12 or 16 mm. Each metal combination has 16 placements. Mixed pairs have a single-metal comparison object, balanced between aluminum and copper. Fitted diameters are 4–28 mm for each object. Hold the 12 opposed axial receivers at 280 mm and test 125/1250, 500/5000 and 1000/10000 Hz with equal summed squared drive amplitudes and identical synthetic noise scales. This gives 1152 paired decisions. The optimizer knows neither the spacing nor the matched volumes.

Assess both members of each comparison together. Check false splits, missed pairs, incorrect metal assignments, and unavailable fits by pair type. These are exposed, additive, stationary sphere signals. Actual sensor noise and drive response can vary with frequency. This test does not choose a hardware frequency or predict performance behind metal.
