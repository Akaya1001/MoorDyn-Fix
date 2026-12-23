"""Write stand-alone input files of cases S1, S2, V1 and T1 to decks/."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moordyn_fix.paths import LIB_FEAM, ROOT, TRAJ_DIR  # noqa: E402
from moordyn_fix.solvers import FEAMooringRunner, build_moordyn_c_deck  # noqa: E402
from moordyn_fix.trajectory import load_trajectory  # noqa: E402

DECKS = ROOT / "decks"


def main() -> None:
    DECKS.mkdir(exist_ok=True)
    feam = FEAMooringRunner(LIB_FEAM)
    for uid in ("S1", "S2", "V1", "T1"):
        tr = load_trajectory(TRAJ_DIR / f"{uid}.npz")
        p, t0 = tr["props"], float(tr["meta"]["T_mean_kn"]) * 1e3
        for n in (40, 41):
            (DECKS / f"{uid}_moordyn_N{n}.dat").write_text(build_moordyn_c_deck(p, num_segs=n)[0])
        if tr["static"]["s_td"] > 0.0:
            spec = {"s_td": tr["static"]["s_td"], "half_window_m": 12.0, "dl_td_m": 0.5, "dl_coarse_m": 20.0}
            (DECKS / f"{uid}_moordyn_graded_0.5m.dat").write_text(build_moordyn_c_deck(p, dtM=2e-5, graded_spec=spec)[0])
        (DECKS / f"{uid}_feamooring_N40.dat").write_text(feam.build_deck(p, 40, dt=0.005, t_init_n=t0))


if __name__ == "__main__":
    main()
