"""Access to the campaign results."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .paths import RESULTS_DIR

DEFAULTS: dict[str, Any] = {"kb": 3.0e6, "cb": 3.0e5, "mu": 0.0, "ei": 0.0, "zeta": 1.0, "cutoff_hz": 2.0}
COUPLING = {"mdc": 50, "contbed": 50, "graded": 50, "closed_form": 50, "mdf421": 5, "mdf353": 5, "feam": 10}


def load_campaign() -> pd.DataFrame:
    """Finished jobs, one row per job (campaign.csv, or the running .jsonl if the CSV is missing)."""
    log = RESULTS_DIR / "campaign.jsonl"
    if log.is_file():
        seen = {}
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r["status"] == "ok" or r["id"] not in seen:
                seen[r["id"]] = r
        df = pd.DataFrame(list(seen.values()))
    else:
        df = pd.read_csv(RESULTS_DIR / "campaign.csv")
    df = df[df["status"] == "ok"].copy()
    df["dl_td"] = pd.to_numeric(df["dl_td"]).fillna(0.0)
    df["cutoff_hz"] = pd.to_numeric(df["cutoff_hz"]).fillna(0.0)
    return df


def select(df: pd.DataFrame, uid: str | None = None, solver: str | None = None, **kw: Any) -> pd.DataFrame:
    """Rows at default physics unless overridden, sorted by segment count."""
    cond = {**DEFAULTS, **kw}
    if "n_sub" not in cond and solver is not None:
        cond["n_sub"] = COUPLING[solver]
    m = np.ones(len(df), dtype=bool)
    if uid is not None:
        m &= (df["uid"] == uid).to_numpy()
    if solver is not None:
        m &= (df["solver"] == solver).to_numpy()
    for k, v in cond.items():
        m &= np.isclose(df[k].to_numpy(dtype=float), v) if not isinstance(v, (list, tuple, range)) else df[k].isin(v).to_numpy()
    return df[m].sort_values(["uid", "n", "dtM"]).drop_duplicates(["uid", "solver", "n", "dl_td", "n_sub", "zeta", "mu", "ei", "kb", "cb"])


def value(df: pd.DataFrame, uid: str, solver: str, n: int = 40, col: str = "DEL_kn", **kw: Any) -> float:
    """Single result, NaN if the job is missing."""
    r = select(df, uid, solver, n=n, **kw)
    return float(r[col].iloc[0]) if len(r) else float("nan")
