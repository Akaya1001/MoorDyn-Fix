"""Export platform trajectories and MoorDyn decks from the raw OpenFAST / FAST.Farm archive.

Only needed once by the authors: it converts the multi-gigabyte simulation archive into one small
.npz per mooring line (int16, lossless with respect to the .outb files).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moordyn_fix.outb_reader import read_openfast_outb  # noqa: E402
from moordyn_fix.paths import TRAJ_DIR  # noqa: E402
from moordyn_fix.trajectory import save_trajectory  # noqa: E402

CASES = {
    (64, 2, 3): ("S1", "vslack_in_band"), (63, 1, 3): ("S2", "vslack_in_band"),
    (270, 4, 2): ("S3", "vslack_in_band"), (312, 3, 3): ("S4", "vslack_in_band"),
    (237, 4, 2): ("S5", "vslack_in_band"), (289, 3, 3): ("V1", "vslack_out_of_band"),
    (209, 9, 2): ("V2", "vslack_out_of_band"), (364, 2, 2): ("T1", "taut"), (371, 7, 3): ("T2", "taut"),
}
MOTIONS = ["PtfmSurge", "PtfmSway", "PtfmHeave", "PtfmRoll", "PtfmPitch", "PtfmYaw"]


def export(uid: str, outb: str, deck: str, line: int, meta: dict) -> None:
    df, info = read_openfast_outb(outb, t_start=0.0)
    df = df[df["Time"] <= 4200.0 + 1e-9]
    pos6 = df[MOTIONS].to_numpy(np.float64).copy()
    pos6[:, 3:] = np.deg2rad(pos6[:, 3:])
    text = Path(deck).read_text(encoding="latin-1")
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    save_trajectory(TRAJ_DIR / f"{uid}.npz", pos6, float(info["dt"]), text, line, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, required=True, help="CSV with the 13 benchmark lines")
    ap.add_argument("--population", type=Path, required=True, help="CSV with the 50-line sample")
    ap.add_argument("--coupled", type=Path, required=True, help="CSV with the coupled five-seed runs")
    args = ap.parse_args()

    def meta(r: pd.Series, stratum: str) -> dict:
        return {
            "stratum": stratum, "ws": round(float(r.ws), 2), "ti": round(float(r.ti), 1),
            "hs": round(float(r.hs), 2), "tp": round(float(r.tp), 1),
        }

    for r in pd.read_csv(args.cases).itertuples():
        key = (int(r.park_id), int(r.turbine), int(r.line))
        if key in CASES:
            uid, stratum = CASES[key]
            export(uid, r.outb_path, r.moordyn_path, int(r.line), meta(r, stratum) | {"T_mean_kn": round(r.T_mean_kn, 1)})
    for i, r in enumerate(pd.read_csv(args.population).itertuples(), 1):
        stratum = "vslack" if bool(r.is_vslack) else "taut"
        export(f"P{i:02d}", r.outb_path, r.moordyn_path, int(r.line),
               meta(r, stratum) | {"T_mean_kn": round(r.T_mean_kn, 1), "DEL_coupled_kn": round(r.DEL_coupled_kn, 2)})
    cp = pd.read_csv(args.coupled)
    for r in cp[cp.num_segs == 40].itertuples():
        lines = [(r.case_code, r.vslack_line, "vslack", r.T_mean_vslack_kn)]
        if r.case_code == "S2":
            lines.append(("S2taut", r.taut_line, "taut", r.T_mean_taut_kn))
        for code, line, stratum, tm in lines:
            export(f"{code}_seed{int(r.seed_idx)}", r.outb_path, r.moordyn_src, int(line), meta(r, stratum) | {"T_mean_kn": round(tm, 1)})
    print(len(list(TRAJ_DIR.glob("*.npz"))), "trajectories in", TRAJ_DIR)


if __name__ == "__main__":
    main()
