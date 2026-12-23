"""Fairlead tension and touchdown reaction of case S2 for the mechanism figure.

Writes data/results/timeseries_S2.npz with the 3600 s evaluation window of every configuration.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moordyn_fix.paths import LIB_MDC_CONTBED, LIB_MDC_STOCK, RESULTS_DIR, TRAJ_DIR  # noqa: E402
from moordyn_fix.solvers import FEAMooringRunner, MoorDynC272Runner, build_moordyn_c_deck  # noqa: E402
from moordyn_fix.trajectory import closed_form_tension_kn, load_trajectory  # noqa: E402

CASE = "S2"
CONFIGS = {
    "closed_form": ("closed_form", 0, None),
    "mdc_N40": ("mdc", 40, None),
    "mdc_N41": ("mdc", 41, None),
    "contbed_N40": ("contbed", 40, None),
    "feam_N40": ("feam", 40, None),
    "graded_1p0": ("graded", 40, 1.0),
    "graded_0p5": ("graded", 40, 0.5),
}


def run(label: str) -> tuple[str, dict[str, np.ndarray]]:
    solver, n, dl_td = CONFIGS[label]
    tr = load_trajectory(TRAJ_DIR / f"{CASE}.npz")
    p, w = tr["props"], tr["window"]
    if solver == "closed_form":
        return label, {"ten_kn": closed_form_tension_kn(tr)[w]}
    if solver == "feam":
        out = FEAMooringRunner().run(p, tr["fair"] - p["fair_xyz0"], num_elems=n, dt=tr["dt"], substep=10,
                                     t_init_n=float(tr["meta"]["T_mean_kn"]) * 1e3)
        return label, {"ten_kn": out["fair_ten_kn"][w]}
    spec, dtm = None, 1e-3
    if solver == "graded":
        spec = {"s_td": tr["static"]["s_td"], "half_window_m": 12.0, "dl_td_m": dl_td, "dl_coarse_m": 20.0}
        dtm = 4e-5 * dl_td
    deck, fair_line, td_line, probe = build_moordyn_c_deck(p, num_segs=n, dtM=dtm, graded_spec=spec)
    if solver != "graded":
        probe = int(round(tr["static"]["s_td"] / (p["length_m"] / n)))
    out = MoorDynC272Runner(LIB_MDC_CONTBED if solver == "contbed" else LIB_MDC_STOCK).run(
        deck, tr["fair"], tr["fair_vel"], p["fair_xyz0"], dt=tr["dt"], n_sub=50, fair_line_id=fair_line,
        td_line_id=td_line, td_node_idx=probe, return_td_diagnostics=True)
    return label, {"ten_kn": out["fair_ten_kn"][w], "node_z_m": out["td_node_z_m"][w],
                   "node_bz_kn": out["td_node_bz_kn"][w], "node_idx": np.array([probe])}


def main() -> None:
    tr = load_trajectory(TRAJ_DIR / f"{CASE}.npz")
    data = {"time_s": tr["time"][tr["window"]], "z_fair_m": tr["fair"][tr["window"], 2],
            "depth_m": np.array([tr["props"]["depth"]]), "dt": np.array([tr["dt"]])}
    with mp.get_context("fork").Pool(3, maxtasksperchild=1) as pool:
        for label, res in pool.imap_unordered(run, CONFIGS, chunksize=1):
            data.update({f"{label}_{k}": v.astype(np.float32) for k, v in res.items()})
            np.savez_compressed(RESULTS_DIR / f"timeseries_{CASE}.npz", **data)
            print(label, "done", flush=True)


if __name__ == "__main__":
    main()
