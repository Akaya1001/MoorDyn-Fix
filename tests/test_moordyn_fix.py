"""Fast checks that need no compiled solver, plus one short solver comparison if libraries exist."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moordyn_fix.clearance import best_num_segs, node_clearance, screen_line  # noqa: E402
from moordyn_fix.fatigue import compute_del, dnv_chain_damage  # noqa: E402
from moordyn_fix.paths import LIB_MDC_CONTBED, LIB_MDC_STOCK, TRAJ_DIR  # noqa: E402
from moordyn_fix.trajectory import closed_form_tension_kn, load_trajectory  # noqa: E402


@pytest.fixture(scope="module")
def s2():
    return load_trajectory(TRAJ_DIR / "S2.npz")


def test_del_of_sine_equals_range():
    t = np.arange(0.0, 1000.0, 0.01)
    # 1 Hz sine: one full cycle of range 2A per second
    assert compute_del(5.0 * np.sin(2.0 * math.pi * t), 0.01) == pytest.approx(10.0, rel=0.01)


def test_damage_is_cubic():
    a, b = (dnv_chain_damage(x, 0.3)["D_25yr"] for x in (10.0, 100.0))
    assert b / a == pytest.approx(1000.0)


def test_node_clearance():
    assert node_clearance(183.87, 818.573, 40) == pytest.approx(0.309, abs=0.002)
    assert node_clearance(100.0, 1000.0, 10) == pytest.approx(0.0, abs=1e-9)


def test_screening_flags_s2_and_not_taut(s2):
    fair = s2["fair"][s2["window"]].mean(axis=0)
    assert screen_line(s2["props"], fair, s2["sigma_z_m"], 40)["susceptible"]
    assert not screen_line(s2["props"], fair, s2["sigma_z_m"], 38)["susceptible"]
    assert best_num_segs(s2["props"], fair, 40) != 40
    t1 = load_trajectory(TRAJ_DIR / "T1.npz")
    fair = t1["fair"][t1["window"]].mean(axis=0)
    assert not screen_line(t1["props"], fair, t1["sigma_z_m"], 40)["susceptible"]


def test_closed_form_mean_is_suspended_weight(s2):
    ten = closed_form_tension_kn(s2)[s2["window"]]
    assert ten.mean() == pytest.approx(s2["props"]["w_sub_npm"] * s2["H_fair_m"] * 1e-3, rel=1e-3)


def test_closed_form_inertia_dominates(s2):
    p, w = s2["props"], s2["window"]
    quasi_static = p["w_sub_npm"] * (s2["fair"][w, 2] + p["depth"]) * 1e-3
    assert compute_del(closed_form_tension_kn(s2)[w], s2["dt"]) > 2.0 * compute_del(quasi_static, s2["dt"])


SOLVER_CODE = """
import sys; sys.path.insert(0, {root!r})
from moordyn_fix.fatigue import compute_del
from moordyn_fix.paths import *
from moordyn_fix.solvers import MoorDynC272Runner, build_moordyn_c_deck
from moordyn_fix.trajectory import closed_form_tension_kn, load_trajectory
tr = load_trajectory(TRAJ_DIR / "S2.npz")
n, p = 6000, tr["props"]
deck, fl, tl, pr = build_moordyn_c_deck(p, num_segs=40)
out = MoorDynC272Runner({lib}).run(deck, tr["fair"][:n], tr["fair_vel"][:n], p["fair_xyz0"], dt=tr["dt"],
                                   fair_line_id=fl, td_line_id=tl, td_node_idx=pr)
print("RATIO", compute_del(out["fair_ten_kn"][1200:], tr["dt"]) / compute_del(closed_form_tension_kn(tr)[1200:n], tr["dt"]))
"""


@pytest.mark.skipif(not (LIB_MDC_STOCK.exists() and LIB_MDC_CONTBED.exists()), reason="solver libraries not built")
@pytest.mark.parametrize(("lib", "low", "high"), [("LIB_MDC_CONTBED", 0.9, 1.15), ("LIB_MDC_STOCK", 5.0, 30.0)])
def test_contact_patch_removes_artefact(lib, low, high):
    # Separate processes: the two builds export identical symbols
    res = subprocess.run([sys.executable, "-c", SOLVER_CODE.format(root=str(ROOT), lib=lib)],
                         capture_output=True, text=True, check=True)
    ratio = float(res.stdout.split("RATIO")[1])
    assert low < ratio < high
