# Data

`trajectories/*.npz`: platform motion of one simulation and one mooring line, 4200 s at 0.05 s. Read it with
`moordyn_fix.trajectory.load_trajectory()`.

| File | Origin |
|---|---|
| `S1`–`S5`, `V1`, `V2`, `T1`, `T2` | FAST.Farm simulations of 15 MW floating wind farms (OpenFAST v3.4.1) |
| `S1_seed1` … `V1_seed5` | Single-turbine OpenFAST runs with five wind and wave seeds, hanging line |
| `S2taut_seed1` … `S2taut_seed5` | Same runs of S2, windward taut line |

Each file holds the six platform motions as 16-bit integers with scale and offset (the resolution of the OpenFAST
output), the MoorDyn input file, the line number and the sea state.

`results/campaign.csv`: one row per single-line run with solver, segment count, parameters, damage-equivalent load
(`DEL_kn`), mean, minimum and maximum tension, and node clearance.
`results/coupled_runs.csv`: loads of the 24 coupled OpenFAST runs.
`results/archive_lines.csv.gz`: static geometry and loads of all 7920 lines of the farm archive
(runs simulated twice are counted once). `s_susp_std_m` is the standard deviation of the quasi-static suspended length.
