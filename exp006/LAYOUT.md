# 014–016 | Pair accuracy and receiver placement

## 014 compared with 012

Both runs counted 192/192 correctly. The 64 singles had the same 60 exact successes. Of 64 pairs, the metal combinations stayed at 53 correct in aggregate and the shape/metal combinations went from 51 to 50. Exact recovery requires both labels at their respective centers within 1 mm. That improved from 14 to 20 of 32 at lower noise and 6 to 11 at higher noise. Eleven previous misses passed and no exact successes regressed. In 014, 95 decisions lacked at least one candidate fit and three pairs lacked their true combination. Only four pair placements and two correlated noise scales were used. These are development cases with additive fields, no shielding and a fixed catalog.

## 015 | Isolate distance

    .venv/bin/python exp006/layout.py
    .venv/bin/python exp006/test_layout.py

The output results/015.csv compares 12 point receivers, each observing the axial component at 500 and 5000 Hz, at equal radius from the scene origin. A cap uses two rings on one side, opposed uses one ring per side, and surround samples a sphere. These ideal layouts test viewing geometry and are not mechanical portal drawings.

Two isolated spherical responses are added with 32 mm center spacing, 384 cubic mm each. We randomize the pair direction and midpoint for 100 trials. Assume known count, radii, metals, gain and uniform drive. Normalized noise SD is 1e-7 independently per real and imaginary component after equal tone scaling. For the six center coordinates, compute the Jacobian J. The local covariance bound for an unbiased estimator is SD² times the inverse of JᵀJ. Report the larger of the two square roots of the individual 3D covariance block traces. Median and p90 summarize that bound across placements. This is neither measured error nor a probability of falling within 1 mm.

For two 6061 spheres, median bounds in mm were

| Radius | Cap | Opposed | Surround |
|---|---:|---:|---:|
| 70 mm | 0.0476 | 0.0299 | 0.0446 |
| 140 mm | 1.131 | 0.736 | 1.354 |
| 280 mm | 31.83 | 20.58 | 42.35 |

At 70 mm the opposed p90 was 0.094 mm versus 0.060 for surround. No layout dominated every metric. A tenfold noise increase multiplies these bounds by ten. Large values indicate poor local conditioning. A bounded or biased estimator may behave very differently. No measured field sensitivity, transmitter decay, direct coupling, motion or real vehicle is included.

## 016 | Estimate unknown counts, labels and positions

    .venv/bin/python exp006/layout_fit.py full 6

Return results/016-full/016.zip. Repeat to resume. For smoke testing replace full with quick. No FEM files needed.

96 new base scenes × three layouts × three radii × two noise levels yield 1,728 paired decisions. Each combination has 16 blanks, 32 singles and 48 pairs. Each base scene reuses noise and initial guesses across conditions. All fits use the same ±30 mm search box, known radius, two possible metals, and a 12 mm minimum accepted pair separation. Truth pairs are 32 mm apart. The optimizer does not receive that spacing. A post-fit separation filter can discard candidate solutions. Report missing and true_missing alongside accuracy. This controlled experiment uses spheres to isolate geometry and distance. Its rates cannot be compared directly with the FEM catalog trials. Test irregular targets again before selecting a physical layout.
