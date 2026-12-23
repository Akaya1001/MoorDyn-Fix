"""LaTeX table bodies and key numbers of the manuscript (written to data/results/tables/)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moordyn_fix.clearance import stored_sweep_std  # noqa: E402
from moordyn_fix.paths import RESULTS_DIR  # noqa: E402
from moordyn_fix.results import load_campaign, select, value  # noqa: E402

OUT = RESULTS_DIR / "tables"
SLACK = ["S1", "S2", "S3", "S4", "S5", "V1", "V2"]
NINE = [*SLACK, "T1", "T2"]
SCAN = list(range(34, 47))


def num(x: float, d: int = 1) -> str:
    return "--" if not np.isfinite(x) else f"{x:.{d}f}"


def feam_best(df: pd.DataFrame, uid: str) -> tuple[float, int]:
    """Finite-element DEL on the finest mesh with a static solution."""
    r = select(df, uid, "feam", n=[40, 41, 42, 50, 60, 80])
    return (float(r["DEL_kn"].iloc[-1]), int(r["n"].iloc[-1])) if len(r) else (math.nan, 0)


def solver_table(df: pd.DataFrame) -> str:
    rows = []
    for u in NINE:
        cells = [num(value(df, u, "closed_form")) if u in SLACK else "--"]
        fe, n = feam_best(df, u)
        cells.append(f"{num(fe)} ({n})" if n else "--")
        for s in ("mdf421", "mdc", "contbed"):
            r = select(df, u, s, n=SCAN)
            cells += [num(value(df, u, s, 40)), num(r["DEL_kn"].min()), num(r["DEL_kn"].max())]
            if s != "mdf421":
                cells.append(num(r["T_mean_kn"].max() - r["T_mean_kn"].min()))
        rows.append(f"{u} & " + " & ".join(cells) + r" \\")
    return "\n".join(rows)


def mean_ci(x: list[float]) -> str:
    a = np.array(x, dtype=float)
    if len(a) < 5 or not np.isfinite(a).all():
        return "--"
    return f"${a.mean():.1f} \\pm {student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)):.1f}$"


def seed_table(df: pd.DataFrame, coupled: pd.DataFrame) -> str:
    rows = []
    for code, label in (("S1", "S1"), ("S2", "S2"), ("V1", "V1"), ("S2taut", "S2, taut line")):
        src, col = code.replace("taut", ""), "DEL_taut_kn" if "taut" in code else "DEL_vslack_kn"
        uids = [f"{code}_seed{k}" for k in range(1, 6)]
        for n in (40, 41):
            c = coupled[(coupled["case_code"] == src) & (coupled["num_segs"] == n)][col].tolist()
            cell = mean_ci(c) if n == 40 else (f"{c[0]:.1f}\\textsuperscript{{a}}" if c else "--")
            cells = [label if n == 40 else "", str(n), cell]
            cells += [mean_ci([value(df, u, s, n) for u in uids]) for s in ("mdf421", "mdc", "contbed", "feam")]
            cells.append(mean_ci([value(df, u, "closed_form") for u in uids]) if n == 40 and "taut" not in code else "")
            rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def sensitivity_table(df: pd.DataFrame) -> str:
    """DEL for parameter variations; columns: baseline, friction, bending, axial damping, seabed stiffness and damping."""
    var = [{}, {"mu": 0.3}, {"mu": 0.6}, {"ei": 1e6}, {"zeta": 0.1}, {"zeta": 3.0}, {"kb": 3e5}, {"kb": 3e7}, {"cb": 3e4}, {"cb": 3e6}]
    rows = []
    for u in ("S1", "S2", "V1", "T1"):
        first = True
        for s, n in (("mdc", 40), ("mdc", 41), ("mdc", 160), ("contbed", 40), ("contbed", 160)):
            if u == "T1" and s == "contbed":
                continue
            x = [value(df, u, s, n, **v) for v in var]
            name = "stock" if s == "mdc" else "ContBed"
            rows.append(f"{u if first else ''} & {name}, {n} & " + " & ".join(num(y) if np.isfinite(y) else "--" for y in x) + r" \\")
            first = False
    return "\n".join(rows)


def key_numbers(df: pd.DataFrame) -> dict[str, Any]:
    k: dict[str, Any] = {}
    scan = []
    for u in SLACK:
        sweep = stored_sweep_std(u)
        for s in ("mdf421", "mdc", "contbed"):
            r = select(df, u, s, n=SCAN)
            scan.append(pd.DataFrame({"solver": s, "in_band": r["d_node_m"] <= 3.0 * sweep, "q": r["DEL_kn"] / value(df, u, "closed_form")}))
    k["scan_vs_closed_form"] = {
        f"{s}_{'in' if b else 'out'}": {"n": len(g), "min": g["q"].min(), "median": g["q"].median(), "max": g["q"].max()}
        for (s, b), g in pd.concat(scan).groupby(["solver", "in_band"])}
    k["feam_vs_closed_form"] = {
        f"{r.uid}_{int(r.n)}": r.DEL_kn / value(df, r.uid, "closed_form") - 1.0
        for u in SLACK for r in select(df, u, "feam", n=[20, 38, 39, 40, 41, 42, 44, 50, 60, 80]).itertuples()}
    k["refinement"] = {f"{u}_{s}": {int(r.n): r.DEL_kn for r in select(df, u, s, n=[40, 80, 160, 320, 480, 640]).itertuples()}
                       for u in ("S1", "S2", "S3", "V1", "T1") for s in ("mdc", "contbed", "feam")}
    k["bands"] = {f"{u}_{s}_{c}": [b["DEL_kn"].min(), b["DEL_kn"].max()] for u in ("S1", "S2", "S3", "V1", "T1")
                  for s in ("mdc", "contbed") for c in (40, 80, 160, 320)
                  if len(b := select(df, u, s, n=list(range(c - 2, c + 3)))) == 5}
    g = df[df["solver"] == "graded"]
    k["three_zone"] = {f"{r.uid}_{r.dl_td}": [r.DEL_kn, r.T_mean_kn, r.wall_s] for r in g.itertuples()}
    k["coupling"] = {f"{u}_{s}_{n}": {50 / m: value(df, u, s, n, n_sub=m) for m in (1, 2, 5, 10, 25, 50)}
                     for u, n in (("S1", 41), ("S2", 41), ("V1", 40), ("T1", 40), ("T2", 40)) for s in ("mdc", "mdf421")}
    k["filter"] = {f"{u}_{s}": {str(c): value(df, u, s, 40, cutoff_hz=c) for c in (0.0, 5.0, 2.0, 1.0)}
                   for u in ("S1", "S2", "V1") for s in ("contbed", "closed_form")}
    k["constant_BA"] = {f"{u}_{n}": value(df, u, "mdc", n, zeta=z) for u in ("S1", "S2", "V1", "T1") for n, z in ((40, 1), (80, 2), (160, 4))}
    k["version"] = {f"{u}_{n}": [value(df, u, "mdf353", n), value(df, u, "mdf421", n)] for u in NINE for n in (40, 41)}
    p = df[df["uid"].str.match(r"P\d\d")]
    k["sample"] = [{
        "uid": u, "stratum": p.loc[p["uid"] == u, "stratum"].iloc[0], "T_h": p.loc[p["uid"] == u, "T_h_kn"].iloc[0],
        "clearance_over_sigma_s": float(select(p, u, "mdc", n=40)["d_node_m"].iloc[0]) / stored_sweep_std(u)
        if p.loc[p["uid"] == u, "stratum"].iloc[0] == "vslack" else None,
        **{f"{s}_{n}": value(p, u, s, n) for s, n in (("mdc", 40), ("mdc", 160), ("contbed", 40), ("contbed", 80), ("feam", 40), ("closed_form", 40))},
        "D_mdc": value(p, u, "mdc", 40, "DFF10_D_25yr"), "D_feam": value(p, u, "feam", 40, "DFF10_D_25yr"),
    } for u in sorted(p["uid"].unique())]
    return k


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_campaign()
    (OUT / "solvers.tex").write_text(solver_table(df) + "\n")
    (OUT / "seeds.tex").write_text(seed_table(df, pd.read_csv(RESULTS_DIR / "coupled_runs.csv")) + "\n")
    (OUT / "sensitivity.tex").write_text(sensitivity_table(df) + "\n")
    (OUT / "key_numbers.json").write_text(json.dumps(key_numbers(df), indent=1, default=float) + "\n")
    print((OUT / "solvers.tex").read_text())


if __name__ == "__main__":
    main()
