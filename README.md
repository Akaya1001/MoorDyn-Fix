# MoorDyn-Fix

Lumped-mass mooring models such as MoorDyn evaluate seabed contact only at their nodes. For a chain
that hangs almost vertically from the fairlead to the seabed, this can produce spurious tension
spikes and fatigue loads that are ten times too high.

This repository contains

- **a contact patch for MoorDyn-C v2.7.2** (`patches/moordyn_contbed.patch`, "MoorDyn-ContBed"),
- **a check of input files** that finds susceptible lines before any simulation,
- **drivers and scripts** to compare MoorDyn-F, MoorDyn-C and FEAMooring on the same fairlead motion,
- **the benchmark data** of the accompanying manuscript (A. Mondschein and S. Cioni, in preparation for
  *Wind Energy Science*).

It belongs to the wind-farm project [WE-PIG-NN](https://github.com/Akaya1001/WE-PIG-NN), which supplied the
simulated platform motions.

## The problem

| 1 Hz damage-equivalent load in kN | S1 | S2 | V1 |
|---|---|---|---|
| MoorDyn-C v2.7.2, 40 segments | **118.0** | **122.4** | 5.1 |
| MoorDyn-C v2.7.2 with contact patch, 40 segments | 18.2 | 11.2 | 5.0 |
| Finite elements (FEAMooring, 80 elements) | 19.3 | 12.4 | 4.9 |
| Closed-form solution | 17.6 | 11.0 | 4.8 |

S1 and S2 are 15 MW mooring chains with a node close to the touchdown point at 40 segments. V1 has no
node there at 40 segments. The closed-form solution is `T = (w + m a) H` plus axial drag, with the weight
and mass per length `w` and `m`, the fairlead height `H` above the seabed and the fairlead acceleration `a`.

## Check your own input file

```bash
pip install -r requirements.txt
python scripts/check_touchdown_clearance.py decks/S2_moordyn_N40.dat --line-id 1 --sigma-z 0.27 --drift-z -1.13
```

A node within three standard deviations of the touchdown point motion marks 94 % of the hanging lines with high
fatigue loads in our archive (1848 lines). `--sigma-z` is the standard deviation of vertical fairlead motion. `--drift-x` and `--drift-z` shift the
fairlead to its mean position under load, `--surge` adds slow horizontal motion. Do not leave it out for slightly inclined lines: it moves
their touchdown point by metres. The script needs no compiled
library. It reads MoorDyn v2 input files.

## Use the contact patch

```bash
git clone --branch v2.7.2 https://github.com/FloatingArrayDesign/MoorDyn.git
cd MoorDyn
git apply /path/to/MoorDyn-Fix/patches/moordyn_contbed.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
```

The patch replaces the on/off contact of a node by a ramp over the height that the node represents. It
changes only `source/Line.cpp`, needs no new input, and leaves flat, tensioned lines practically unchanged.

Limits: with seabed friction the results are not mesh-converged, and there is no independent reference. Single
meshes can still deviate, so check governing lines with a second segment count or finite elements. Contact is spread over up to half a segment above and below the seabed, so node positions near
touchdown have no physical meaning. The ramp height depends on the mesh, so the patch is a regularization
and not a converging contact model. It was tested in still water only. It is not part of the official
MoorDyn release.

## Reproduce the study

```bash
bash drivers/build.sh                    # solver libraries, see drivers/README.md
python -m pytest tests                   # about 10 s
python scripts/run_campaign.py           # about 5 h on 24 threads, can be interrupted and resumed
python scripts/make_timeseries.py        # about 40 min
python scripts/make_figures.py
python scripts/make_tables.py
```

The finished results are in `data/results/campaign.csv`, one row per run.

| Path | Content |
|---|---|
| `patches/` | Contact patch for MoorDyn-C and convergence patch for FEAMooring |
| `drivers/` | C, C++ and Fortran drivers, build script |
| `moordyn_fix/` | Solver wrappers, trajectory processing, closed-form tension, fatigue measures, clearance check |
| `scripts/` | Campaign, figures, tables, input-file check, archive statistics |
| `decks/` | Stand-alone MoorDyn and FEAMooring input files of S1, S2, V1 and T1 |
| `data/trajectories/` | Platform motions of the nine benchmark lines and of the five-seed runs |
| `data/results/` | Campaign results and statistics of all 7920 lines of the farm archive |

The trajectories of the 50-line sample (`P01`–`P50`) are part of the Zenodo archive only, which `scripts/build_zenodo_archive.py` builds. Without them, run the
campaign with `--blocks` and leave out `sample`.

If you drive a mooring solver with recorded motion, read the section on boundary motion in
[`drivers/README.md`](drivers/README.md) first. A coupling step of 0.05 s cuts the calculated fatigue load of
a hanging chain by about a quarter.

## License

MIT for scripts and drivers, BSD-3-Clause for the MoorDyn-C patch, Apache-2.0 for the FEAMooring patch, CC BY 4.0
for data. See [`LICENSE`](LICENSE).
