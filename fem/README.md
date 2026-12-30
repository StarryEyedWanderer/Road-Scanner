# Experiment 002 | Finite plate and a metal sphere

**Question.** When a source illuminates a finite metal plate, how much does the
secondary field change when copper replaces aluminum behind it? This is a
stationary 3D material experiment. It has no moving vehicles or people.
The solution uses Netgen OCC geometry, Netgen tetrahedral meshing and NGSolve
H(curl) assembly and sparse factorization. No custom FEM solver is required.

## Run from the repo root

    bash fem.sh smoke
    bash fem.sh full

The two modes use different output directories, so smoke is optional. The
wrapper creates a separate .venv-fem and installs NGSolve 6.2.2608 with
Netgen. On Linux x86-64 use CPython 3.12 or 3.13 with venv. For an alternative
interpreter use PYTHON=python3.13 on first creation. No desktop UI or GPU is
required. If the OCCT import reports missing libGL.so.1, install the system
OpenGL runtime (libGL1 on openSUSE).

Full runs 66 linear solves **sequentially**. Sparse direct factorization can use
several GB. The largest plate grid measured during development had about
177k complex unknowns. Peak RAM and runtime of full solves are unverified.
Close memory-heavy apps. Repeat the same command to resume finished solves.
Use one process per folder. To run offline after installation:

    .venv-fem/bin/python fem/study.py full

Choose --out results/fem-retry for an independent run or a changed code version.
Return **results/fem-full/fem-results.zip**. It contains REPORT.md, fields.csv,
contrast.csv, and manifest.json. The raw results stay local under results/.
For a quick full-report plumbing test with a mocked solver use
`.venv-fem/bin/python fem/test_study.py`. This does not validate the physics.

## Geometry and fields

* Nonmagnetic sphere of radius 5 mm at the origin. Conductivity 58 MS/m for
  annealed copper near 100% IACS, 25 MS/m for a representative 6061-T6 alloy
  (about 40 nOhm m). Both approximate room-temperature properties. Relative
  permeability is 1. No steel, hysteresis or temperature dependence.
* Square 6061 plate, 28 x 28 mm in plan, z from 10 to 12 mm. The nearest
  surface is 5 mm from the sphere. For bare controls the same mesh has
  zero plate conductivity. Empty controls turn off sphere conductivity.
* Ideal axial magnetic dipole at z = 32 mm for plate and bare runs.
  Its primary vector potential is normalized to unit incident Bz at the origin
  in empty space. The plate alters the excitation of the sphere and the sphere
  changes currents in the plate. The primary field is prescribed. No drive
  impedance or receiver electronics are simulated.
* Five point receivers on the positive z axis at 5, 50, 250, 500 and 1000 mm
  from the plate's top surface. The dipole stays at a fixed position as
  receiver distance varies. The 5 mm receiver is between the dipole and plate.
  All receivers evaluate secondary fields only. A finite plate allows fields
  around its edges. It is not a closed box.
* Time convention exp(+i omega t). With unit relative permeability everywhere,
  the scattered potential satisfies
  curl curl As + (i omega mu0 sigma + epsilon) As = -i omega mu0 sigma Aincident.
  The electric potential is absorbed into the total vector potential.
  Conductivity is zero in air. A small positive regularizer in inverse square
  meters controls gradient null modes. Outer tangential As is set to zero.
  Secondary Bz comes from the Biot-Savart integral of induced currents over
  both conductors, including for receivers outside the truncated mesh.
  Bz is normalized by the free-space incident field at the sample center.
  No absolute sensitivity or safe exposure follows from these ratios.

## Validation and interpretation

The independent check uses a sphere in a uniform field, no plate. With
u = radius * sqrt(i omega mu0 sigma) and axial center distance d, the exact
secondary-to-primary ratio is (radius/d)^3 [3 coth(u)/u - 3/u^2 - 1].
The primary is different from the plate experiment, so use the bare dipole
control for attenuation comparisons. Sphere errors compare complex values.

Netgen uses three mesh settings, quadratically curved geometry and NGSolve
order 2 type-1 edge elements. The full study checks both metals at 500 Hz
and 5 kHz. For the plate response compare the complex difference Cu minus Al,
not the difference in magnitudes. The report flags sphere error or final
mesh change above 5%, outer-domain change above 2%, or regularizer change
above 1%. These provisional tolerances are engineering choices. Track
absolute differences too, since tiny contrasts can have huge relative changes.
Domain tests remesh the geometry and can include mesh effects. Conductivity
sensitivity uses a separate +/-5% assumption for the plate at the middle grid.
All change ratios use the current run as denominator. Only the final two
meshes enter the convergence flag. Inspect all three in contrast.csv.

Even passing all screens does not validate a sensor. For controlled material
tests, compare measured empty-plate drift with the Cu-Al difference before
claiming distinguishability. The previous toy classifier's noise units have
no calibrated mapping to these fields. Two noiseless tone results alone
do not establish an advantage for simultaneous excitation.

## References

- [NGSolve Maxwell and H(curl) examples](https://docu.ngsolve.org/latest/i-tutorials/unit-2.4-Maxwell/Maxwell.html)
- [Copper Development Association C11000](https://alloys.copper.org/alloy/C11000)
- [6061-T6 typical resistivity](https://www.matweb.com/search/datasheet.aspx?matguid=b8d536e0b9b54bd7b69e4124d8f1d20a)
- [Conducting-sphere response](https://metodos-eletromagneticos.readthedocs.io/en/latest/content/fdem/inductive_sources/sphere/sphereFEM_excitation_factor.html)
