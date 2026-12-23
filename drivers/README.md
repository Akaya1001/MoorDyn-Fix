# Building the solver libraries

The Python code expects these shared libraries in `build/` (or in the directory named by the
environment variable `MOORDYN_FIX_LIB`):

| Library | Solver | Source |
|---|---|---|
| `libmdc272_orig_driver.so` | MoorDyn-C v2.7.2, unmodified | `mdc272_fast_driver.cpp` |
| `libmdc272_contbed_driver.so` | MoorDyn-C v2.7.2 with `moordyn_contbed.patch` | `mdc272_fast_driver.cpp` |
| `libmd421_fast_driver.so` | MoorDyn-F of OpenFAST v4.2.1, double precision | `md421_fast_driver.c` |
| `libmd353_fast_driver.so` | MoorDyn-F of OpenFAST v3.5.3, double precision (optional) | `md353_fast_driver.c` |
| `libfeam_fast_driver.so` | FEAMooring of OpenFAST v3.5.3 with `feamooring_vertical_line.patch` | `feam_fast_driver.f90` |

`build.sh` runs all steps below. It needs git, CMake, GCC, gfortran and LAPACK.

```bash
bash drivers/build.sh
```

## Boundary motion

A prescribed trajectory must reach the solver with a continuous velocity, otherwise the inertial
tension is wrong:

- `MoorDyn_Step()` of MoorDyn-C holds the fairlead velocity constant within one coupling step.
  With the 0.05 s samples passed directly, the force sampled at the end of a step misses about half of
  the inertial tension of a hanging chain.
- FEAMooring needs the motion at its own substeps. Linear interpolation has the same effect.
- OpenFAST binary output stores 16-bit integers. Above 2 to 3 Hz the fairlead motion is quantization
  noise, and its second derivative enters the tension.

The drivers therefore use a 2 Hz zero-phase low-pass, a cubic spline, and small coupling steps
(`n_sub`: 50 per 0.05 s sample for MoorDyn-C, 5 for MoorDyn-F, 10 for FEAMooring).

## Changes to FEAMooring

The upstream static solver does not converge for near-vertical lines with a long grounded part.
`feamooring_vertical_line.patch` changes:

1. an L-shaped initial guess with a 30 m bend radius for slack lines,
2. seabed contact active from the first static iteration,
3. damped Newton updates (at most 10 m per iteration), zero-initialized work arrays, and an abort on NaN,
4. zero initial strain, so that `LUnstrLen` is the unstretched length,
5. a small bending stiffness of 1e4 N m² as regularization,
6. a larger band-matrix work array.

Items 4 and 5 change the model, the others only the path to the solution. Compile with
`-finit-local-zero`: the module reads local variables before setting them, and without the flag the
static solution can fail with NaN.
