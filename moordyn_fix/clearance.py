"""Static touchdown clearance of the MoorDyn grid, evaluated before any dynamic simulation.

A line is susceptible to the nodal contact artefact if a node lies within the band that the
touchdown point sweeps along the line. Its standard deviation sigma_s equals that of the vertical
fairlead motion, sigma_z, for a line without horizontal tension. If some horizontal tension
remains, horizontal fairlead motion changes the suspended length as well and sigma_s >> sigma_z.

The artefact needs a steep line at touchdown. A tensioned catenary leaves the seabed tangentially
with radius a = T_h / w; if a is much larger than the segment length, nodes lift off gradually.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .paths import TRAJ_DIR
from .trajectory import load_trajectory, static_touchdown

RATIO_LIMIT = 3.0
#: Touchdown radius T_h / w in segment lengths above which a line counts as a resolved catenary.
RADIUS_LIMIT = 3.0


def node_clearance(s_susp: float, length: float, num_segs: int) -> float:
    """Distance along the line between the static touchdown point and the nearest node."""
    dl = length / num_segs
    phase = (s_susp / dl) % 1.0
    return min(phase, 1.0 - phase) * dl


def touchdown_sweep_std(props: dict[str, Any], fair: np.ndarray) -> float:
    """Standard deviation of the quasi-static suspended length over a fairlead trajectory (time, 3)."""
    return float(np.std([static_touchdown(props, x)["s_susp"] for x in fair]))


def stored_sweep_std(uid: str) -> float:
    """``touchdown_sweep_std`` of a published trajectory, sampled every 0.5 s."""
    tr = load_trajectory(TRAJ_DIR / f"{uid}.npz")
    return touchdown_sweep_std(tr["props"], tr["fair"][tr["window"]][::10])


def shifted_fairlead(props: dict[str, Any], fair: np.ndarray, distance: float, heave: float = 0.0) -> np.ndarray:
    """Move the fairlead by ``distance`` horizontally away from the anchor and by ``heave`` upwards."""
    direction = fair[:2] - props["anch_xyz"][:2]
    out = np.array(fair, dtype=float)
    out[:2] += distance * direction / max(1e-6, float(np.linalg.norm(direction)))
    out[2] += heave
    return out


def screen_line(
    props: dict[str, Any], fair_mean: np.ndarray, sigma_z: float, num_segs: int, surge_amplitude: float = 0.0,
) -> dict[str, Any]:
    """Return static touchdown quantities and a susceptibility flag for one line and grid."""
    length = float(props["length_m"])
    static = static_touchdown(props, fair_mean)
    res: dict[str, Any] = {"num_segs": num_segs, "dl_m": length / num_segs, **static}
    if static["s_td"] <= 0.0:
        return {**res, "d_node_m": math.nan, "ratio": math.nan, "delta_s_m": 0.0,
                "radius_m": math.nan, "susceptible": False}
    d_node = node_clearance(static["s_susp"], length, num_segs)
    delta_s = 0.0
    if surge_amplitude > 0.0:
        far, near = (static_touchdown(props, shifted_fairlead(props, fair_mean, s * surge_amplitude))["s_susp"]
                     for s in (1.0, -1.0))
        delta_s = abs(far - near)
    ratio = d_node / max(sigma_z, 1e-9)
    radius = static["T_h_kn"] * 1e3 / float(props["w_sub_npm"])
    in_band = ratio <= RATIO_LIMIT or 0.5 * delta_s >= d_node
    return {**res, "d_node_m": d_node, "ratio": ratio, "delta_s_m": delta_s, "radius_m": radius,
            "susceptible": bool(in_band and radius < RADIUS_LIMIT * length / num_segs)}


def best_num_segs(props: dict[str, Any], fair_mean: np.ndarray, around: int, half_range: int = 3) -> int:
    """Segment count near ``around`` whose nodes are farthest from the static touchdown point."""
    s_susp = static_touchdown(props, fair_mean)["s_susp"]
    candidates = range(max(2, around - half_range), around + half_range + 1)
    return max(candidates, key=lambda n: node_clearance(s_susp, float(props["length_m"]), n) * n)
