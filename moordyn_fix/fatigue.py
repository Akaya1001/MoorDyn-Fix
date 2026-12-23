"""Rainflow damage-equivalent loads and an illustrative DNV-OS-E301 damage extrapolation."""
from __future__ import annotations

import math

import fatpack
import numpy as np


def compute_del(signal: np.ndarray, dt: float, m: float = 3.0, f_eq: float = 1.0) -> float:
    """Damage-equivalent load range (sum(n_i S_i^m) / N_eq)^(1/m) with N_eq = f_eq * duration."""
    ranges = fatpack.find_rainflow_ranges(np.asarray(signal, dtype=np.float64))
    if len(ranges) == 0:
        return 0.0
    return float((np.sum(ranges**m) / (f_eq * len(signal) * dt)) ** (1.0 / m))


def dnv_chain_damage(
    del_1hz_kn: float,
    d_vol_m: float,
    years: float = 25.0,
    dff: float = 10.0,
    a_d_mpa3: float = 6.0e10,
    vol_to_nom: float = 1.80,
) -> dict[str, float]:
    """Single-sea-state damage for studless chain in seawater (DNV-OS-E301, m = 3, a_D = 6e10).

    The nominal stress uses the two-bar area A = (pi / 2) d_nom^2 with d_nom = d_vol / 1.80.
    """
    d_nom = d_vol_m / vol_to_nom
    area = 0.5 * math.pi * d_nom**2
    stress = del_1hz_kn * 1e-3 / area
    d25 = years * 365.25 * 86400.0 * stress**3 / a_d_mpa3
    return {"d_nom_mm": d_nom * 1e3, "D_25yr": d25, "DFF10_D_25yr": dff * d25}
