"""Platform trajectories, fairlead kinematics, static touchdown and the closed-form tension.

The 6-DOF platform motions come from OpenFAST binary output, which stores every channel as a
16-bit integer. Above about 2-3 Hz the fairlead motion therefore contains only quantization noise
(white floor q^2 / 12 / f_N). Because fairlead tension of a hanging chain is dominated by inertia,
the second time derivative of that noise contaminates the damage-equivalent load. All solvers in
this repository are therefore driven by the same trajectory: a zero-phase 6th-order Butterworth
low-pass at 2 Hz, followed by a C2 cubic spline.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

from .solvers import nwtc_fairlead_trajectory, parse_moordyn_line_props

CUTOFF_HZ = 2.0
T_DISCARD_S = 600.0


def save_trajectory(path: Path, pos6: np.ndarray, dt: float, deck: str, line_id: int, meta: dict[str, Any]) -> None:
    """Store a 6-DOF trajectory losslessly as int16 with per-channel scale and offset."""
    lo, hi = pos6.min(axis=0), pos6.max(axis=0)
    scale = np.where(hi > lo, (hi - lo) / 65000.0, 1.0)
    packed = np.round((pos6 - lo) / scale - 32500.0).astype(np.int16)
    np.savez_compressed(
        path, packed=packed.T, scale=scale, offset=lo, dt=dt, deck=deck, line_id=line_id,
        meta=np.array([(k, str(v)) for k, v in meta.items()], dtype=str),
    )


def load_trajectory(path: Path, cutoff_hz: float | None = CUTOFF_HZ) -> dict[str, Any]:
    """Load a stored trajectory and derive filtered fairlead kinematics for one mooring line."""
    z = np.load(path)
    dt = float(z["dt"])
    raw6 = (z["packed"].T.astype(np.float64) + 32500.0) * z["scale"] + z["offset"]
    pos6 = raw6
    if cutoff_hz is not None:
        pos6 = sosfiltfilt(butter(6, cutoff_hz, fs=1.0 / dt, output="sos"), raw6, axis=0)
    time = np.arange(pos6.shape[0]) * dt
    deck = str(z["deck"]).splitlines()
    props = parse_moordyn_line_props(deck, int(z["line_id"]))
    fair, _, _ = nwtc_fairlead_trajectory(pos6, props["fair_xyz0"], dt)
    window = time >= T_DISCARD_S
    spline = CubicSpline(time, fair)
    out = {
        "dt": dt, "time": time, "window": window, "pos6": pos6, "deck": deck, "props": props,
        "line_id": int(z["line_id"]), "fair": fair, "spline": spline, "fair_vel": spline(time, 1),
        "meta": {str(k): str(v) for k, v in z["meta"]},
    }
    mean = fair[window].mean(axis=0)
    out["static"] = static_touchdown(props, mean)
    out["H_fair_m"] = float(mean[2] + props["depth"])
    out["sigma_z_m"] = float(np.std(fair[window, 2]))
    return out


def static_touchdown(props: dict[str, Any], fair_mean: np.ndarray) -> dict[str, float]:
    """Inelastic grounded catenary at the mean fairlead position."""
    L = float(props["length_m"])
    H = float(fair_mean[2] + props["depth"])
    X = float(math.hypot(fair_mean[0] - props["anch_xyz"][0], fair_mean[1] - props["anch_xyz"][1]))
    w = float(props["w_sub_npm"])
    if L <= math.hypot(X, H) + 0.05:
        return {"s_td": 0.0, "s_susp": L, "T_h_kn": float("nan"), "X": X, "H": H}
    if L >= X + H:
        return {"s_td": L - H, "s_susp": H, "T_h_kn": 0.0, "X": X, "H": H}

    def g(a: float) -> float:
        return L - math.sqrt(H * (H + 2.0 * a)) + a * math.acosh(1.0 + H / a) - X

    hi = (L * L - H * H) / (2.0 * H)
    if g(hi) <= 0.0:
        return {"s_td": 0.0, "s_susp": L, "T_h_kn": hi * w * 1e-3, "X": X, "H": H}
    lo = 1e-8
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(mid) < 0.0 else (lo, mid)
    s = math.sqrt(H * (H + 2.0 * hi))
    return {"s_td": L - s, "s_susp": s, "T_h_kn": hi * w * 1e-3, "X": X, "H": H}


def closed_form_tension_kn(tr: dict[str, Any]) -> np.ndarray:
    """Fairlead tension of an inextensible, vertically hanging chain (T_h = 0) in still water.

    T(t) = (w + m_l * a) * H(t) + 0.5 * rho * Cdt * pi * d * H(t) * v |v|

    H is the fairlead height above the seabed, v and a its rate and acceleration. All suspended
    links move with the fairlead; links that are laid down or picked up do so at zero tension.
    """
    p, t = tr["props"], tr["time"]
    H = tr["fair"][:, 2] + p["depth"]
    v = tr["spline"](t, 1)[:, 2]
    a = tr["spline"](t, 2)[:, 2]
    drag = 0.5 * p["rho"] * p["cd_ax"] * math.pi * p["diam"] * H * v * np.abs(v)
    return ((p["w_sub_npm"] + p["mass_per_m"] * a) * H + drag) * 1e-3
