# 003 | Closed spherical shell and stand-off

Quick analytical comparison, using the original NumPy/SciPy environment. From repo root:

    .venv/bin/python fem/test_shell.py
    .venv/bin/python fem/shell.py

Output is results/shell.csv. A reference copy is in fem/shell-example.csv.
No NGSolve run is required.

## What changed

002b had 40 solves. At 50 mm the 500 Hz fine-mesh drift-corrected minimum
margin was 1.466e-5 versus 1.306e-5 using equal-budget dual tones. At all
five gaps raw margins were negative and corrected margins positive for
both grids and all tone sets (nominal and +/-2.5% plate conductivity).
The 5 kHz outer-domain change fell to at most 1.13% but mesh changes
remained as high as 8.02%. This compares the same two mesh levels as 002.
Calibration is specific to each known gap and geometry. See RECHECK.md.

003 replaces the plate with a seamless concentric aluminum shell, inner
radius 10 mm, outer radius 12 mm, surrounding a 5 mm radius conducting
sphere. Both source and receiver are outside on the positive z axis.
Keep the exact sample sizes, conductivities, frequencies and normalization
of 002. There is no plate edge. The geometry change also changes curvature,
surface area and current paths, so the difference cannot be assigned solely
to edge leakage. This is a stationary nonmagnetic quasistatic model.

## Method

Expand azimuthal vector potential in angular modes sin(theta) P'_l(cos theta).
The radial part R satisfies
r² R'' + 2r R' - [l(l+1)+i omega mu sigma r²]R = 0.
Air solutions are r^l and r^(-l-1). In conductors use modified spherical
Bessel functions i_l and k_l, keeping only the regular solution at the
origin. With constant permeability match R and its radial derivative
at each interface. For y=r R'/R the scattered to incident ratio in air
at that radius is (l-y)/(l+1+y). Sum exterior on-axis secondary Bz over
48 modes. Tests include a separate numerical integration of the radial
equation, the uniform sphere dipole term, zero conductivity and 64-mode
comparison. For the bare control, contrast agrees with 002's finest
no-plate FEM within 0.006% at 500 Hz and 0.80% at 5 kHz.

## Reading results

moving_source=False holds the dipole at 32 mm from center. True places
it at the receiver radius with fixed dipole moment for each independent
static calculation. No vehicle dynamics are modeled. Only the induced
field is evaluated, excluding direct coupling, electronic noise, alignment
error and sensor saturation. The co-located idealization is not a physical
coil design. All fields are relative to the same empty-space incident field
at the origin for a source at 32 mm.

Contrast means the magnitude of complex copper minus aluminum response.
shell_over_bare uses identical source and receiver settings for both cases.
Drift projection uses the same convention as 002b, recalibrated on shell
data. A negative margin means that at least one simulated point is on
the wrong side of the nominal decision boundary. These outputs cannot
establish a real detection range or predict a metal vehicle body.
