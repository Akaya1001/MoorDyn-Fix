"""Check a MoorDyn v2 input file for nodes near the static touchdown point.

Example:
    python scripts/check_touchdown_clearance.py decks/S2_moordyn_N40.dat --line-id 1 --sigma-z 0.27 --drift-z -1.13

The result depends on decimetres. Pass the mean fairlead position under load with --drift-x and
--drift-z (heave, pitch, tide) and the amplitude of slow horizontal motion with --surge. With --write-graded the script writes the same line with a refined touchdown zone.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moordyn_fix.clearance import best_num_segs, screen_line, shifted_fairlead  # noqa: E402
from moordyn_fix.solvers import build_moordyn_c_deck, parse_moordyn_line_props  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck", type=Path, help="MoorDyn v2 input file")
    ap.add_argument("--line-id", type=int, default=1)
    ap.add_argument("--sigma-z", type=float, required=True, help="standard deviation of vertical fairlead motion [m]")
    ap.add_argument("--drift-x", type=float, default=0.0, help="mean fairlead offset away from the anchor [m]")
    ap.add_argument("--drift-z", type=float, default=0.0, help="mean vertical fairlead offset, upwards positive [m]")
    ap.add_argument("--surge", type=float, default=0.0, help="amplitude of slow horizontal fairlead motion [m]")
    ap.add_argument("--write-graded", type=Path, default=None, help="write a deck with a refined touchdown zone")
    ap.add_argument("--dl-td", type=float, default=0.5, help="segment length in the refined zone [m]")
    ap.add_argument("--half-window", type=float, default=12.0, help="half width of the refined zone [m]")
    args = ap.parse_args()

    props = parse_moordyn_line_props(args.deck.read_text(encoding="latin-1").splitlines(), args.line_id)
    fair = shifted_fairlead(props, props["fair_xyz0"], args.drift_x, args.drift_z)
    n = int(props["num_segs_orig"])
    res = screen_line(props, fair, args.sigma_z, n, args.surge)
    print(f"Line {args.line_id}: N = {n}, segment length {res['dl_m']:.2f} m")
    if math.isnan(res["ratio"]):
        print("  No line on the seabed at the mean position; the nodal contact artefact cannot occur.")
        return
    print(f"  suspended length {res['s_susp']:.2f} m, horizontal tension {res['T_h_kn']:.1f} kN, "
          f"touchdown radius {res['radius_m']:.1f} m")
    print(f"  nearest node {res['d_node_m']:.2f} m from touchdown = {res['ratio']:.1f} sigma_z; "
          f"suspended length varies by {res['delta_s_m']:.2f} m with surge")
    if res["susceptible"]:
        alt = best_num_segs(props, fair, n)
        print(f"  SUSCEPTIBLE: a node lies in the swept touchdown band. N = {alt} maximizes the clearance.")
        print("  Changing N does not help with seabed friction or large surge; use the contact patch there.")
    else:
        reason = "touchdown curvature is resolved" if res["radius_m"] >= 3.0 * res["dl_m"] else "no node in the swept band"
        print(f"  OK: {reason}.")
    if args.write_graded is not None:
        spec = {"s_td": res["s_td"], "half_window_m": args.half_window, "dl_td_m": args.dl_td, "dl_coarse_m": 20.0}
        deck, *_ = build_moordyn_c_deck(props, dtM=4e-5 * args.dl_td, graded_spec=spec)
        args.write_graded.write_text(deck, encoding="utf-8")
        print(f"  wrote {args.write_graded}")


if __name__ == "__main__":
    main()
