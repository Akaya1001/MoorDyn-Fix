"""Touchdown statistics of all mooring lines of the FAST.Farm archive.

Runs that were simulated twice on two machines with bit-identical results are counted once.

Classifies every line with one criterion: the static catenary at the mean simulated fairlead
position leaves the fairlead at 80 degrees or more to the horizontal.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moordyn_fix.clearance import RATIO_LIMIT, node_clearance, touchdown_sweep_std  # noqa: E402
from moordyn_fix.outb_reader import read_openfast_outb  # noqa: E402
from moordyn_fix.paths import RESULTS_DIR  # noqa: E402
from moordyn_fix.solvers import nwtc_fairlead_trajectory  # noqa: E402
from moordyn_fix.trajectory import static_touchdown  # noqa: E402

ANGLE_DEG = 80.0
HIGH_DEL_KN = 30.0
A_D = 6.0e10
KEEP = ["stage", "park_id", "turbine", "line", "ws", "ti", "hs", "tp", "length_m", "diam_m", "mass_per_m", "w_sub_npm",
        "H_fair_sim_m", "z_fair_std_sim_m", "T_mean_kn", "T_min_kn", "DEL_coupled_kn"]


def static_columns(r: pd.Series) -> pd.Series:
    """Fairlead angle, suspended length and node clearance at the mean platform pose (small pitch and roll)."""
    yaw = math.radians(r.yaw_mean_deg)
    x = r.surge_mean_m + r.fair_x * math.cos(yaw) - r.fair_y * math.sin(yaw)
    y = r.sway_mean_m + r.fair_x * math.sin(yaw) + r.fair_y * math.cos(yaw)
    props = {"length_m": r.length_m, "depth": r.depth, "w_sub_npm": r.w_sub_npm, "anch_xyz": np.array([r.anch_x, r.anch_y, r.anch_z])}
    st = static_touchdown(props, np.array([x, y, r.H_fair_sim_m - r.depth]))
    if st["s_td"] <= 0.0:
        return pd.Series({"angle_deg": math.nan, "T_h_kn": st["T_h_kn"], "s_susp_m": st["s_susp"], "d_node_m": math.nan})
    angle = math.degrees(math.atan2(r.w_sub_npm * st["s_susp"] * 1e-3, st["T_h_kn"]))
    return pd.Series({"angle_deg": angle, "T_h_kn": st["T_h_kn"], "s_susp_m": st["s_susp"],
                      "d_node_m": node_clearance(st["s_susp"], r.length_m, 40)})


def sweep(job: tuple[str, list[dict]]) -> list[tuple[int, float]]:
    """Standard deviation of the quasi-static suspended length for the hanging lines of one turbine."""
    path, lines = job
    df, info = read_openfast_outb(path, t_start=600.0)
    pos6 = df[["PtfmSurge", "PtfmSway", "PtfmHeave", "PtfmRoll", "PtfmPitch", "PtfmYaw"]].to_numpy(np.float64).copy()
    pos6[:, 3:] = np.deg2rad(pos6[:, 3:])
    out = []
    for r in lines:
        props = {"length_m": r["length_m"], "depth": r["depth"], "w_sub_npm": r["w_sub_npm"],
                 "anch_xyz": np.array([r["anch_x"], r["anch_y"], r["anch_z"]])}
        fair, _, _ = nwtc_fairlead_trajectory(pos6, np.array([r["fair_x"], r["fair_y"], r["fair_z"]]), float(info["dt"]))
        out.append((r["row"], touchdown_sweep_std(props, fair[::10])))
    return out


def drop_repeated_turbines(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep the first of all turbine records whose three lines have identical results."""
    val = ["T_mean_kn", "T_min_kn", "DEL_coupled_kn"]
    wide = raw.pivot(index="outb_path", columns="line", values=val)
    first = wide.loc[raw["outb_path"].unique()].drop_duplicates().index
    return raw[raw["outb_path"].isin(first)].reset_index(drop=True)


def add_sweep(raw: pd.DataFrame, df: pd.DataFrame, workers: int) -> None:
    hang = raw[df["angle_deg"] >= ANGLE_DEG].copy()
    hang["row"] = hang.index
    jobs = [(p, g.to_dict("records")) for p, g in hang.groupby("outb_path")]
    df["s_susp_std_m"] = math.nan
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(sweep, jobs, chunksize=8):
            for row, val in res:
                df.loc[row, "s_susp_std_m"] = val


def summarize(df: pd.DataFrame) -> dict[str, float]:
    h = df[df["hanging"]]
    band = h["d_node_m"] <= RATIO_LIMIT * h["s_susp_std_m"]
    band_z = h["d_node_m"] <= RATIO_LIMIT * h["z_fair_std_sim_m"]
    high = h["DEL_coupled_kn"] > HIGH_DEL_KN
    free = h["T_h_kn"] == 0.0
    q = lambda s: {"n": int(len(s)), "median": round(float(s.median()), 2), "p95": round(float(s.quantile(0.95)), 2), "max": round(float(s.max()), 2)}  # noqa: E731
    d = h["DEL_coupled_kn"]
    return {
        "lines": len(df), "hanging": len(h), "hanging_no_horizontal_tension": int(free.sum()),
        "in_band": int(band.sum()), "high_del": int(high.sum()), "high_del_in_band": int((high & band).sum()),
        "high_del_out_of_band": int((high & ~band).sum()),
        "vertical_motion_only": {"in_band": int(band_z.sum()), "high_del_in_band": int((high & band_z).sum()),
                                 "high_del_out_of_band": int((high & ~band_z).sum())},
        "no_horizontal_tension": {"in_band": int((free & band).sum()), "in_band_high_del": int((free & band & high).sum()),
                                  "out_of_band": int((free & ~band).sum()), "out_of_band_high_del": int((free & ~band & high).sum())},
        "inclined": {"in_band": int((~free & band).sum()), "in_band_high_del": int((~free & band & high).sum()),
                     "out_of_band": int((~free & ~band).sum()), "out_of_band_high_del": int((~free & ~band & high).sum())},
        "DEL_hanging": q(d), "DEL_in_band": q(d[band]), "DEL_out_of_band": q(d[~band]),
        "DEL_out_of_band_no_horizontal_tension": q(d[~band & free]),
        "DEL_in_band_no_horizontal_tension": q(d[band & free]), "DEL_other_lines": q(df.loc[~df["hanging"], "DEL_coupled_kn"]),
        "T_min_kn": round(float(h["T_min_kn"].min()), 1), "T_min_over_mean": round(float((h["T_min_kn"] / h["T_mean_kn"]).min()), 3),
        "T_min_median_kn": round(float(h["T_min_kn"].median()), 1),
        "node_weight_kn": [round(float(v), 1) for v in np.quantile(h["w_sub_npm"] * h["length_m"] / 40e3, [0, 1])],
        "DFF10_D25_above_1": int((h["D25"] * 10 > 1).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--census", type=Path, default=None, help="raw census CSV (authors only); default: published table")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    table = RESULTS_DIR / "archive_lines.csv.gz"
    if args.census is not None:
        raw = drop_repeated_turbines(pd.read_csv(args.census, low_memory=False))
        print(len(raw) // 3, "turbine records from", raw["outb_path"].str.extract(r"/laeufe/(.*)/Cond")[0].nunique(), "simulations")
        df = pd.concat([raw[KEEP], raw.apply(static_columns, axis=1)], axis=1)
        add_sweep(raw, df, args.workers)
        df.round(4).to_csv(table, index=False)
    df = pd.read_csv(table)
    df["hanging"] = df["angle_deg"] >= ANGLE_DEG
    area = math.pi / 2.0 * (df["diam_m"] * 1e3 / 1.8) ** 2
    df["D25"] = 25 * 365.25 * 86400 / A_D * (df["DEL_coupled_kn"] * 1e3 / area) ** 3
    res = summarize(df)
    (RESULTS_DIR / "archive_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
