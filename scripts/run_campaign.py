"""Single-line replay campaign: phase scans, refinement, sensitivities, sample and five-seed replays.

Every job runs in its own process because the MoorDyn-F binding and the two MoorDyn-C builds keep
global state. Finished jobs are appended to data/results/campaign.jsonl; restarting skips them.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moordyn_fix.clearance import node_clearance  # noqa: E402
from moordyn_fix.fatigue import compute_del, dnv_chain_damage  # noqa: E402
from moordyn_fix.moordyn_f import MoorDynFastRunner, modify_moordyn_lines  # noqa: E402
from moordyn_fix.paths import LIB_MDC_CONTBED, LIB_MDC_STOCK, LIB_MDF_353, LIB_MDF_421, RESULTS_DIR, TRAJ_DIR  # noqa: E402
from moordyn_fix.solvers import FEAMooringRunner, MoorDynC272Runner, build_moordyn_c_deck  # noqa: E402
from moordyn_fix.trajectory import closed_form_tension_kn, load_trajectory  # noqa: E402

OUT = RESULTS_DIR / "campaign.jsonl"
DEFAULTS: dict[str, Any] = {
    "kb": 3.0e6, "cb": 3.0e5, "mu": 0.0, "ei": 0.0, "zeta": 1.0, "dl_td": None,
    "cutoff_hz": 2.0, "n_sub": 50,
}


def simulate(job: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    tr = load_trajectory(TRAJ_DIR / f"{job['uid']}.npz", job["cutoff_hz"])
    p, dt, n, sub = tr["props"], tr["dt"], int(job["n"]), int(job["n_sub"])
    solver = job["solver"]
    if solver == "closed_form":
        return closed_form_tension_kn(tr), tr
    if solver in ("mdc", "contbed", "graded"):
        spec = None
        if solver == "graded":
            spec = {"s_td": tr["static"]["s_td"], "half_window_m": 12.0, "dl_td_m": job["dl_td"], "dl_coarse_m": 20.0}
        deck, fair_line, td_line, probe = build_moordyn_c_deck(
            p, num_segs=n, dtM=job["dtM"], kb=job["kb"], cb=job["cb"], ei=job["ei"], zeta=job["zeta"],
            mu=job["mu"], graded_spec=spec,
        )
        run = MoorDynC272Runner(LIB_MDC_CONTBED if solver == "contbed" else LIB_MDC_STOCK)
        out = run.run(deck, tr["fair"], tr["fair_vel"], p["fair_xyz0"], dt=dt, n_sub=sub,
                      fair_line_id=fair_line, td_line_id=td_line, td_node_idx=probe)
        return out["fair_ten_kn"], tr
    if solver in ("mdf421", "mdf353"):
        extra = None
        if job["mu"] > 0.0:
            extra = {"mu_kT": f"{job['mu']:.6f}", "mu_kA": f"{job['mu']:.6f}", "cv": "2.0e6"}
        lines, env = modify_moordyn_lines(tr["deck"], num_segs=n, dtM=job["dtM"], kb=job["kb"], cb=job["cb"],
                                          single_line=tr["line_id"], extra_options=extra)
        t = tr["time"]
        tf = np.minimum(np.arange((len(t) - 1) * sub + 1) * (dt / sub), t[-1])
        q = CubicSpline(t, tr["pos6"])
        out = MoorDynFastRunner(LIB_MDF_421 if solver == "mdf421" else LIB_MDF_353).run(
            lines, q(tf), dt=dt / sub, vel=q(tf, 1), acc=q(tf, 2), n_ramp=200 * sub, n_hold=200 * sub, **env)
        return out["outputs"][::sub, 0].astype(np.float64) * 1e-3, tr
    if solver == "feam":
        out = FEAMooringRunner().run(p, tr["fair"] - p["fair_xyz0"], num_elems=n, dt=dt, substep=sub,
                                     bottm_stiff=job["kb"], t_init_n=float(tr["meta"]["T_mean_kn"]) * 1e3)
        return out["fair_ten_kn"], tr
    raise ValueError(solver)


def execute(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    rec = dict(job)
    try:
        tension, tr = simulate(job)
        sig = tension[tr["window"]]
        if not np.isfinite(sig).all():
            raise RuntimeError("non-finite tension")
        p, st = tr["props"], tr["static"]
        d_vol = float(p["diam"])
        delta = compute_del(sig, tr["dt"])
        rec.update(
            DEL_kn=delta, T_mean_kn=float(sig.mean()), T_min_kn=float(sig.min()), T_max_kn=float(sig.max()),
            T_std_kn=float(sig.std()), **dnv_chain_damage(delta, d_vol), length_m=p["length_m"],
            w_wet_npm=p["w_sub_npm"], T_h_kn=st["T_h_kn"], s_susp_m=st["s_susp"], H_fair_m=tr["H_fair_m"],
            sigma_z_m=tr["sigma_z_m"], stratum=tr["meta"]["stratum"],
            d_node_m=node_clearance(st["s_susp"], p["length_m"], int(job["n"])) if st["s_td"] > 0 else None,
            status="ok",
        )
    except Exception as exc:  # keep the campaign running and record the failure
        rec["status"] = f"error: {str(exc)[:160]}"
    rec["wall_s"] = round(time.perf_counter() - t0, 1)
    return rec


def make_job(block: str, uid: str, solver: str, n: int, **kw: Any) -> dict[str, Any]:
    j = {**DEFAULTS, "block": block, "uid": uid, "solver": solver, "n": n}
    if solver in ("mdf421", "mdf353"):
        j["n_sub"] = 5
    if solver == "feam":
        j["n_sub"] = 10
    j["dtM"] = 1e-3 * min(1.0, 40.0 / n)
    j.update(kw)
    j["id"] = "|".join(str(j[k]) for k in (
        "uid", "solver", "n", "dl_td", "dtM", "n_sub", "kb", "cb", "mu", "ei", "zeta", "cutoff_hz"))
    return j


def build_jobs() -> list[dict[str, Any]]:
    slack = ["S1", "S2", "S3", "S4", "S5", "V1", "V2"]
    nine = slack + ["T1", "T2"]
    key = ["S1", "S2", "V1", "T1"]
    jobs: list[dict[str, Any]] = []
    add = lambda *a, **k: jobs.append(make_job(*a, **k))  # noqa: E731

    # Long single runs first so that they do not form a tail at the end
    for uid in ("S1", "S2", "V1"):
        add("graded", uid, "graded", 40, dl_td=0.25, dtM=1e-5)
    for solver in ("mdc", "contbed"):
        for n in (640, 480):
            add("refinement", "S2", solver, n)
    add("refinement", "T1", "mdc", 640)
    for uid in ("S1", "S2", "V1"):
        for dl, dtm in ((0.5, 2e-5), (1.0, 4e-5), (2.0, 8e-5)):
            add("graded", uid, "graded", 40, dl_td=dl, dtM=dtm)

    # Reference solutions
    for uid in nine:
        if uid[0] != "T":
            add("reference", uid, "closed_form", 40)
        for n in (40, 60):
            add("reference", uid, "feam", n)
    for uid in key:
        for n in (20, 38, 39, 41, 42, 80):
            add("reference", uid, "feam", n)
        for kb in (3e5, 3e7):
            add("seabed", uid, "feam", 40, kb=kb)

    # The static finite-element solver fails on some meshes; these replace 40 and 60 elements
    for uid in ("S3", "S4", "S5", "V2"):
        for n in (42, 50):
            add("reference", uid, "feam", n)

    # Coupling-step and filter studies on artefact-free grids
    for uid, n in (("S1", 41), ("S2", 41), ("V1", 40)):
        for sub in (1, 2, 5, 10, 25):
            add("coupling", uid, "mdc", n, n_sub=sub)
            add("coupling", uid, "contbed", 40, n_sub=sub)
        for sub in (1, 2, 10):
            add("coupling", uid, "mdf421", n, n_sub=sub)
        for fc in (1.0, 5.0, None):
            add("filter", uid, "contbed", 40, cutoff_hz=fc)
            add("filter", uid, "closed_form", 40, cutoff_hz=fc)

    for uid in ("T1", "T2"):
        for sub in (1, 2, 10):
            add("coupling", uid, "mdc", 40, n_sub=sub)
            add("coupling", uid, "mdf421", 40, n_sub=sub)

    # Phase scan
    for uid in nine:
        for n in range(34, 47):
            for solver in ("mdc", "contbed", "mdf421"):
                add("phase", uid, solver, n)

    # Release comparison (OpenFAST v3.5.3 against v4.2.1)
    for uid in nine:
        for n in (40, 41):
            add("version", uid, "mdf353", n)

    # Friction, bending stiffness, seabed parameters, axial damping
    for uid in key:
        for mu in (0.3, 0.6):
            for n in (40, 41, 80, 160):
                add("friction", uid, "mdc", n, mu=mu)
                add("friction", uid, "contbed", n, mu=mu)
            for n in (40, 41):
                add("friction", uid, "mdf421", n, mu=mu)
        for ei in (1e4, 1e5, 1e6):
            for n in (40, 41, 80):
                for solver in ("mdc", "contbed"):
                    dtm = 1e-3 * min(1.0, 40.0 / n)
                    if ei == 1e6:
                        dtm = min(dtm, 2.5e-4 if n >= 80 else 5e-4)
                    add("bending", uid, solver, n, ei=ei, dtM=dtm)
        for kb, cb in ((3e5, 3e5), (3e7, 3e5), (3e6, 3e4), (3e6, 3e6)):
            for solver, ns in (("mdc", (40, 160)), ("contbed", (40, 80))):
                for n in ns:
                    dtm = 1e-3 * min(1.0, 40.0 / n)
                    add("seabed", uid, solver, n, kb=kb, cb=cb, dtM=min(dtm, 2.5e-4) if kb > 1e7 or cb > 1e6 else dtm)
        for zeta, dtm in ((0.1, 1e-3), (0.3, 1e-3), (3.0, 5e-4)):
            for solver in ("mdc", "contbed"):
                for n in (40, 41):
                    add("damping", uid, solver, n, zeta=zeta, dtM=dtm)
        # Refinement at constant physical B_A (zeta grows with N because MoorDyn scales B_A with dL)
        for n, zeta, dtm in ((80, 2.0, 2.5e-4), (160, 4.0, 1.25e-4)):
            add("damping", uid, "mdc", n, zeta=zeta, dtM=dtm)

    # Five-seed replays of coupled trajectories
    for code in ("S1", "S2", "V1", "S2taut"):
        for k in range(1, 6):
            uid = f"{code}_seed{k}"
            if code != "S2taut":
                add("seeds", uid, "closed_form", 40)
                add("seeds", uid, "graded", 40, dl_td=1.0, dtM=4e-5)
            for n in (38, 39, 40, 41, 42):
                for solver in ("mdc", "contbed", "mdf421"):
                    add("seeds", uid, solver, n)
            for n in (40, 41):
                add("seeds", uid, "feam", n)

    # 50-line sample
    for i in range(1, 51):
        uid = f"P{i:02d}"
        if not (TRAJ_DIR / f"{uid}.npz").is_file():  # only in the Zenodo archive
            continue
        tr = load_trajectory(TRAJ_DIR / f"{uid}.npz")
        n_off = max((38, 39, 40, 41, 42), key=lambda n: node_clearance(tr["static"]["s_susp"], tr["props"]["length_m"], n))
        if tr["meta"]["stratum"] == "vslack":
            add("sample", uid, "closed_form", 40)
        for solver, n in (("mdc", 40), ("mdc", n_off), ("mdc", 160), ("contbed", 40), ("contbed", 80), ("feam", 40)):
            add("sample", uid, solver, n, n_off=n_off)

    # Harmonic refinement and phase bands
    bands = {"S1": (80, 160, 320), "S2": (80, 160, 320), "V1": (80, 160, 320), "S3": (80, 160), "T1": (80, 160)}
    for n0 in (80, 160, 320):
        for uid, levels in bands.items():
            if n0 in levels:
                for n in range(n0 - 2, n0 + 3):
                    for solver in ("mdc", "contbed"):
                        add("refinement", uid, solver, n)
    add("refinement", "T1", "contbed", 320)
    add("refinement", "T1", "mdc", 320)

    unique: dict[str, dict[str, Any]] = {}
    for j in jobs:
        unique.setdefault(j["id"], j)
    return list(unique.values())


def load_results() -> pd.DataFrame:
    seen: dict[str, dict[str, Any]] = {}
    if OUT.is_file():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            seen[r["id"]] = r
    return pd.DataFrame(list(seen.values()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--blocks", default="", help="comma-separated subset of blocks")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = build_jobs()
    if args.blocks:
        jobs = [j for j in jobs if j["block"] in args.blocks.split(",")]
    done = load_results()
    ok = set(done.loc[done["status"] == "ok", "id"]) if len(done) else set()
    todo = [j for j in jobs if j["id"] not in ok]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    if args.dry_run:
        print(pd.DataFrame(todo).groupby(["block", "solver"]).size().to_string())
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool, OUT.open("a") as f:
        for k, r in enumerate(pool.imap_unordered(execute, todo, chunksize=1), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{k}/{len(todo)} {(time.time() - t0) / 60:.1f} min] {r['block']} {r['uid']} {r['solver']} N={r['n']} "
                  f"DEL={r.get('DEL_kn', float('nan')):.2f} {r['status']} ({r['wall_s']} s)", flush=True)
    load_results().to_csv(RESULTS_DIR / "campaign.csv", index=False)


if __name__ == "__main__":
    main()
