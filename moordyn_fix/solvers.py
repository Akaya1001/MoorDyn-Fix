"""Input decks and ctypes runners for MoorDyn-C (stock and ContBed) and FEAMooring.

Every runner replays a prescribed fairlead trajectory on a single mooring line.
"""
from __future__ import annotations

import ctypes
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from .paths import LIB_FEAM, LIB_MDC_STOCK


def parse_moordyn_line_props(raw_lines: Sequence[str], line_id: int) -> dict[str, Any]:
    """Extract exact physical & geometric parameters of a single line from MoorDyn v2 file."""
    types_map: dict[str, dict[str, float]] = {}
    points_map: dict[int, tuple[str, float, float, float]] = {}
    line_info: dict[str, Any] = {}
    env = {"g": 9.81, "rho": 1025.0, "depth": 200.0, "kb": 3.0e6, "cb": 3.0e5, "dtM": 0.001}

    section = "top"
    for raw in raw_lines:
        s = raw.strip()
        if not s:
            continue
        u = s.upper()
        if "---" in s:
            if "LINE TYPES" in u:
                section = "types"
            elif "POINTS" in u:
                section = "points"
            elif "LINES" in u:
                section = "lines"
            elif "OPTIONS" in u:
                section = "options"
            elif "OUTPUTS" in u or "END" in u or "NEED THIS" in u:
                section = "end"
            continue
        if u.startswith("END"):
            break
        tok = s.split()
        if section == "types":
            if tok[0].startswith(("TypeName", "(name)")):
                continue
            types_map[tok[0]] = {
                "type_name": tok[0],
                "diam": float(tok[1]),
                "mass_per_m": float(tok[2]),
                "ea": float(tok[3]),
                "ba_zeta": float(tok[4]),
                "ei": float(tok[5]),
                "cd": float(tok[6]),
                "ca": float(tok[7]),
                "cd_ax": float(tok[8]),
                "ca_ax": float(tok[9]),
            }
        elif section == "points":
            if tok[0] in ("ID", "(-)") or not tok[0].isdigit():
                continue
            points_map[int(tok[0])] = (tok[1], float(tok[2]), float(tok[3]), float(tok[4]))
        elif section == "lines":
            if tok[0] in ("ID", "(-)") or not tok[0].isdigit():
                continue
            if int(tok[0]) == line_id:
                line_info = {
                    "line_id": line_id,
                    "ltype": tok[1],
                    "att_a": int(tok[2]),
                    "att_b": int(tok[3]),
                    "length_m": float(tok[4]),
                    "num_segs_orig": int(tok[5]),
                }
        elif section == "options" and len(tok) >= 2:
            k = tok[1].lower()
            try:
                v = float(tok[0])
            except ValueError:
                continue
            if k == "g":
                env["g"] = v
            elif k in ("rho", "rhow"):
                env["rho"] = v
            elif k in ("depth", "wtrdpth", "wtrdepth"):
                env["depth"] = v
            elif k in ("kb", "kbot"):
                env["kb"] = v
            elif k in ("cb", "cbot"):
                env["cb"] = v
            elif k == "dtm":
                env["dtM"] = v

    if not line_info:
        raise ValueError(f"Line {line_id} not found")
    tp = types_map[line_info["ltype"]]
    _, ax, ay, az = points_map[line_info["att_a"]]
    _, fx, fy, fz = points_map[line_info["att_b"]]
    disp_mass = env["rho"] * (math.pi / 4.0) * tp["diam"] ** 2
    w_sub = env["g"] * (tp["mass_per_m"] - disp_mass)
    return {
        **line_info,
        **tp,
        **env,
        "anch_xyz": np.array([ax, ay, az], dtype=np.float64),
        "fair_xyz0": np.array([fx, fy, fz], dtype=np.float64),
        "disp_mass_per_m": disp_mass,
        "w_sub_npm": w_sub,
    }


def nwtc_fairlead_trajectory(
    pos6: np.ndarray, fair_xyz0: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NWTC SmllRotTransD mapping from 6-DOF platform pose to 3-DOF fairlead kinematics.

    pos6: (N, 6) [surge, sway, heave, roll_rad, pitch_rad, yaw_rad]
    Returns:
      fair_pos : (N, 3) global fairlead position [m]
      fair_disp: (N, 3) global displacement fair_pos - fair_xyz0 [m]
      fair_vel : (N, 3) global fairlead velocity [m/s]
    """
    p6 = np.asarray(pos6, dtype=np.float64)
    r0 = np.asarray(fair_xyz0, dtype=np.float64)
    t1 = p6[:, 3]
    t2 = p6[:, 4]
    t3 = p6[:, 5]

    t11 = t1 * t1
    t22 = t2 * t2
    t33 = t3 * t3
    sq = t11 + t22 + t33
    s1 = np.sqrt(1.0 + sq)
    denom = sq * s1

    t12s = t1 * t2 * (s1 - 1.0)
    t13s = t1 * t3 * (s1 - 1.0)
    t23s = t2 * t3 * (s1 - 1.0)

    # TransMat maps global X -> body x; body-fixed r0 maps to global via TransMat^T @ r0
    nz = denom > 0.0
    rot_r0 = np.tile(r0, (p6.shape[0], 1))
    if np.any(nz):
        d = denom[nz]
        m11 = (t11[nz] * s1[nz] + t22[nz] + t33[nz]) / d
        m22 = (t11[nz] + t22[nz] * s1[nz] + t33[nz]) / d
        m33 = (t11[nz] + t22[nz] + t33[nz] * s1[nz]) / d
        m12 = (t3[nz] * sq[nz] + t12s[nz]) / d
        m21 = (-t3[nz] * sq[nz] + t12s[nz]) / d
        m13 = (-t2[nz] * sq[nz] + t13s[nz]) / d
        m31 = (t2[nz] * sq[nz] + t13s[nz]) / d
        m23 = (t1[nz] * sq[nz] + t23s[nz]) / d
        m32 = (-t1[nz] * sq[nz] + t23s[nz]) / d

        # OrMat^T @ r0: row j of OrMat^T is column j of OrMat (m1j, m2j, m3j)
        rx, ry, rz = r0[0], r0[1], r0[2]
        rot_r0[nz, 0] = m11 * rx + m21 * ry + m31 * rz
        rot_r0[nz, 1] = m12 * rx + m22 * ry + m32 * rz
        rot_r0[nz, 2] = m13 * rx + m23 * ry + m33 * rz

    fair_disp = p6[:, :3] + (rot_r0 - r0)
    fair_pos = r0 + fair_disp
    fair_vel = np.gradient(fair_pos, dt, axis=0)
    return (
        np.ascontiguousarray(fair_pos, dtype=np.float64),
        np.ascontiguousarray(fair_disp, dtype=np.float64),
        np.ascontiguousarray(fair_vel, dtype=np.float64),
    )


def estimate_touchdown_arc_s(props: dict[str, Any], fair_pos_mean: np.ndarray) -> float:
    """Solve inelastic catenary for mean fairlead pose to locate touchdown arc coordinate s_td [m from anchor]."""
    L = float(props["length_m"])
    depth = float(props["depth"])
    H = float(fair_pos_mean[2] - (-depth))
    X = float(math.hypot(fair_pos_mean[0] - props["anch_xyz"][0], fair_pos_mean[1] - props["anch_xyz"][1]))
    chord = math.hypot(X, H)
    if L <= chord + 0.2:
        return 0.0  # fully taut, no resting seabed tail
    if L >= X + H:
        # Quasi-vertical hang with horizontal slack excess on seabed (H_F -> 0):
        # suspended length is H, grounded length is L - H
        return max(0.0, L - H)

    # Intermediate partially grounded catenary: chord < L < X + H
    # g(a) = L - sqrt(H*(H + 2a)) + a * acosh(1 + H/a) - X = 0
    # Note: g(0+) = L - H - X < 0; g(a) increases with a up to a_max = (L^2 - H^2)/(2*H)
    def g(a: float) -> float:
        return L - math.sqrt(H * (H + 2.0 * a)) + a * math.acosh(1.0 + H / a) - X

    a_max = max(1e-4, (L * L - H * H) / (2.0 * H))
    if g(a_max) <= 0.0:
        return 0.0  # fully suspended catenary (touchdown slope > 0 at anchor)
    lo, hi = 1e-6, a_max
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    a_sol = 0.5 * (lo + hi)
    l_susp = math.sqrt(H * (H + 2.0 * a_sol))
    return max(0.0, L - l_susp)


def build_moordyn_c_deck(
    props: dict[str, Any],
    num_segs: int = 40,
    dtM: float | None = None,
    kb: float | None = None,
    cb: float | None = None,
    ei: float | None = None,
    zeta: float | None = None,
    mu: float = 0.0,
    fric_damp: float = 2.0e6,
    graded_spec: dict[str, Any] | None = None,
) -> tuple[str, int, int, int]:
    """Generate a MoorDyn v2 text deck for uniform or 3-zone Connect graded segmentation.

    Returns (deck_text, fair_line_id, td_line_id, td_probe_node).
    """
    dtm_v = float(dtM if dtM is not None else props["dtM"])
    kb_v = float(kb if kb is not None else props["kb"])
    cb_v = float(cb if cb is not None else props["cb"])
    ei_v = float(ei if ei is not None else props["ei"])
    ba_v = -abs(float(zeta)) if zeta is not None else float(props["ba_zeta"])
    ax, ay, az = props["anch_xyz"]
    fx, fy, fz = props["fair_xyz0"]
    L = float(props["length_m"])

    lines = [
        "MoorDyn v2 Input File",
        "---------------------- LINE TYPES --------------------------------------------------",
        "TypeName      Diam     Mass/m     EA     BA/-zeta     EI        Cd      Ca      CdAx    CaAx",
        "(name)        (m)      (kg/m)     (N)    (N-s/-)    (N-m^2)     (-)     (-)     (-)     (-)",
        f"{props['ltype']}   {props['diam']:.6f}   {props['mass_per_m']:.4f}   {props['ea']:.6e}   {ba_v:.4e}   {ei_v:.4e}   {props['cd']:.4f}   {props['ca']:.4f}   {props['cd_ax']:.4f}   {props['ca_ax']:.4f}",
        "---------------------- POINTS -------------------------------------------------------",
        "ID  Attachment     X       Y       Z           Mass  Volume  CdA    Ca",
        "(-)   (-)         (m)     (m)     (m)          (kg)  (m3)  (m^2)   (-)",
    ]

    if graded_spec is None:
        lines.extend([
            f"1   Fixed     {ax:.4f}   {ay:.4f}   {az:.4f}   0.0   0.0   0.0   0.0",
            f"2   Coupled   {fx:.4f}   {fy:.4f}   {fz:.4f}   0.0   0.0   0.0   0.0",
            "---------------------- LINES --------------------------------------------------------",
            "ID    LineType      AttachA  AttachB  UnstrLen  NumSegs  LineOutputs",
            "(-)    (name)        (-)      (-)       (m)       (-)     (-)",
            f"1    {props['ltype']}   1   2   {L:.6f}   {int(num_segs)}   -",
        ])
        s_td = float(graded_spec["s_td"]) if isinstance(graded_spec, dict) and "s_td" in graded_spec else 0.0
        probe_node = max(1, min(int(num_segs) - 1, int(round(s_td / (L / num_segs))) + 1)) if s_td > 0 else 1
        fair_lid, td_lid = 1, 1
    else:
        # 2-zone (if s_td near anchor) or 3-zone graded segmentation around touchdown s_td
        s_td = float(graded_spec["s_td"])
        half_w = float(graded_spec.get("half_window_m", 15.0))
        dl_td = float(graded_spec.get("dl_td_m", 0.5))
        dl_coarse = float(graded_spec.get("dl_coarse_m", 20.0))

        s1 = max(0.0, s_td - half_w)
        s2 = min(L - 10.0, s_td + half_w)
        u_dir = np.array([fx - ax, fy - ay], dtype=np.float64)
        r_hor = max(1e-6, float(np.linalg.norm(u_dir)))
        u_hat = u_dir / r_hor

        if s1 >= 10.0:
            # 3-zone: [0, s1] grounded coarse, [s1, s2] fine touchdown, [s2, L] suspended coarse
            L1 = s1
            L2 = s2 - s1
            L3 = L - s2
            N1 = max(2, int(round(L1 / dl_coarse)))
            N2 = max(4, int(round(L2 / dl_td)))
            N3 = max(4, int(round(L3 / dl_coarse)))
            x_c1, y_c1 = ax + min(s1, r_hor - 2.0) * u_hat[0], ay + min(s1, r_hor - 2.0) * u_hat[1]
            x_c2, y_c2 = ax + min(s2, r_hor - 0.5) * u_hat[0], ay + min(s2, r_hor - 0.5) * u_hat[1]
            z_c1 = az + 0.02
            z_c2 = az + max(2.0, s2 - s_td)
            lines.extend([
                f"1   Fixed     {ax:.4f}   {ay:.4f}   {az:.4f}   0.0   0.0   0.0   0.0",
                f"2   Connect   {x_c1:.4f}   {y_c1:.4f}   {z_c1:.4f}   0.0   0.0   0.0   0.0",
                f"3   Connect   {x_c2:.4f}   {y_c2:.4f}   {z_c2:.4f}   0.0   0.0   0.0   0.0",
                f"4   Coupled   {fx:.4f}   {fy:.4f}   {fz:.4f}   0.0   0.0   0.0   0.0",
                "---------------------- LINES --------------------------------------------------------",
                "ID    LineType      AttachA  AttachB  UnstrLen  NumSegs  LineOutputs",
                "(-)    (name)        (-)      (-)       (m)       (-)     (-)",
                f"1    {props['ltype']}   1   2   {L1:.6f}   {N1}   -",
                f"2    {props['ltype']}   2   3   {L2:.6f}   {N2}   -",
                f"3    {props['ltype']}   3   4   {L3:.6f}   {N3}   -",
            ])
            fair_lid, td_lid, probe_node = 3, 2, N2 // 2
        else:
            # 2-zone: [0, s2] fine touchdown, [s2, L] suspended coarse
            L1 = max(20.0, s2)
            L2 = L - L1
            N1 = max(4, int(round(L1 / dl_td)))
            N2 = max(4, int(round(L2 / dl_coarse)))
            frac = L1 / L
            x_c1 = ax + frac * (fx - ax)
            y_c1 = ay + frac * (fy - ay)
            z_c1 = az + frac * (fz - az)
            lines.extend([
                f"1   Fixed     {ax:.4f}   {ay:.4f}   {az:.4f}   0.0   0.0   0.0   0.0",
                f"2   Connect   {x_c1:.4f}   {y_c1:.4f}   {z_c1:.4f}   0.0   0.0   0.0   0.0",
                f"3   Coupled   {fx:.4f}   {fy:.4f}   {fz:.4f}   0.0   0.0   0.0   0.0",
                "---------------------- LINES --------------------------------------------------------",
                "ID    LineType      AttachA  AttachB  UnstrLen  NumSegs  LineOutputs",
                "(-)    (name)        (-)      (-)       (m)       (-)     (-)",
                f"1    {props['ltype']}   1   2   {L1:.6f}   {N1}   -",
                f"2    {props['ltype']}   2   3   {L2:.6f}   {N2}   -",
            ])
            fair_lid, td_lid, probe_node = 2, 1, max(1, N1 // 2)

    lines.extend([
        "---------------------- OPTIONS ------------------------------------------------------",
        f"{dtm_v:.10g}   dtM",
        f"{kb_v:.10g}   kb",
        f"{cb_v:.10g}   cb",
        "90   TmaxIC",
        "0.001   threshIC",
        "9999.0   dtout",
        "1   disableOutput",
        f"{props['g']:.6f}   g",
        f"{props['depth']:.6f}   WtrDpth",
        f"{props['rho']:.6f}   rho",
    ])
    if mu > 0.0:
        lines.append(f"{mu:.6f}   FrictionCoefficient")
        lines.append(f"{fric_damp:.6e}   FricDamp")
    lines.extend([
        "----------------------- OUTPUTS -----------------------------------------------------",
        f"FairTen{fair_lid}",
        "--------------------- need this line ------------------------------------------------",
    ])
    return "\n".join(lines) + "\n", fair_lid, td_lid, probe_node


class MoorDynC272Runner:
    """MoorDyn-C v2.7.2 runner (stock or ContBed library, see drivers/mdc272_fast_driver.cpp)."""

    def __init__(self, so_path: Path = LIB_MDC_STOCK):
        self.so_path = Path(so_path)
        self.lib = ctypes.CDLL(str(self.so_path))
        self.lib.mdc2_run_trajectory.argtypes = [
            ctypes.c_char_p,                    # input_filepath
            ctypes.c_double,                    # dt (sample interval)
            ctypes.c_int,                       # n_sub (coupling steps per sample)
            ctypes.c_int,                       # n_steps
            ctypes.POINTER(ctypes.c_double),    # fair_pos
            ctypes.POINTER(ctypes.c_double),    # fair_vel
            ctypes.POINTER(ctypes.c_double),    # fair_init_pos
            ctypes.c_int,                       # n_ramp
            ctypes.c_int,                       # n_hold
            ctypes.c_int,                       # fair_line_id
            ctypes.c_int,                       # td_line_id
            ctypes.c_int,                       # td_node_idx
            ctypes.POINTER(ctypes.c_double),    # out_fair_ten_n
            ctypes.POINTER(ctypes.c_double),    # out_td_node_z
            ctypes.POINTER(ctypes.c_double),    # out_td_node_bz
            ctypes.c_char_p,                    # err_msg
        ]
        self.lib.mdc2_run_trajectory.restype = ctypes.c_int

    def run(
        self,
        deck_text: str,
        fair_pos: np.ndarray,
        fair_vel: np.ndarray,
        fair_xyz0: np.ndarray,
        dt: float = 0.05,
        n_ramp: int = 200,
        n_hold: int = 200,
        n_sub: int = 50,
        fair_line_id: int = 1,
        td_line_id: int = 1,
        td_node_idx: int = 1,
        return_td_diagnostics: bool = False,
    ) -> dict[str, np.ndarray]:
        n_steps = int(fair_pos.shape[0])
        fp = np.ascontiguousarray(fair_pos, dtype=np.float64)
        fv = np.ascontiguousarray(fair_vel, dtype=np.float64)
        f0 = np.ascontiguousarray(fair_xyz0, dtype=np.float64)

        out_ten = np.zeros(n_steps, dtype=np.float64)
        out_z = np.zeros(n_steps, dtype=np.float64) if return_td_diagnostics else None
        out_bz = np.zeros(n_steps, dtype=np.float64) if return_td_diagnostics else None
        err_buf = ctypes.create_string_buffer(1025)

        with tempfile.NamedTemporaryFile("w", suffix=".dat", prefix="mdc2_", delete=False) as tf:
            tf.write(deck_text)
            tmp_path = tf.name

        try:
            rc = self.lib.mdc2_run_trajectory(
                tmp_path.encode("utf-8"),
                ctypes.c_double(dt),
                ctypes.c_int(int(n_sub)),
                ctypes.c_int(n_steps),
                fp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                fv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                f0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(n_ramp),
                ctypes.c_int(n_hold),
                ctypes.c_int(fair_line_id),
                ctypes.c_int(td_line_id),
                ctypes.c_int(td_node_idx),
                out_ten.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if out_z is not None else ctypes.POINTER(ctypes.c_double)(),
                out_bz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if out_bz is not None else ctypes.POINTER(ctypes.c_double)(),
                err_buf,
            )
            if rc != 0:
                msg = err_buf.value.decode("utf-8", errors="replace")
                raise RuntimeError(f"MoorDyn-C rc={rc}: {msg}")
        finally:
            for ext in ("", ".out", ".ic"):
                p_rm = tmp_path + ext if ext else tmp_path
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass
            base_no_ext = os.path.splitext(tmp_path)[0]
            for ext in (".out", ".MD.out", "_Line1.out", "_Line2.out", "_Line3.out"):
                if os.path.exists(base_no_ext + ext):
                    try:
                        os.remove(base_no_ext + ext)
                    except OSError:
                        pass

        res = {"fair_ten_kn": out_ten * 1e-3}
        if return_td_diagnostics:
            res["td_node_z_m"] = out_z
            res["td_node_bz_kn"] = out_bz * 1e-3
        return res


# Fallback guesses for the initial top tension (N): the static Newton solve of FEAMooring is not
# globally convergent for near-vertical lines. Tension statistics from different guesses agree within 2 %.
FEAM_TENSION_GUESSES_N = (3e5, 1.4e6, 1.8e6, 1.5e5, 5e6, 2.5e5, 1.1e6, 9e5, 4e5, 2.5e6, 8e6, 1.6e6, 7e5, 6e5, 2e5, 1e5)


class FEAMooringRunner:
    """FEAMooring runner (cubic-Hermite Garrett-rod finite elements)."""

    def __init__(self, so_path: Path = LIB_FEAM):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.feam_run_trajectory.argtypes = [
            ctypes.c_char_p,                    # input_file_c
            ctypes.c_int,                       # input_file_len
            ctypes.c_double,                    # dt_c
            ctypes.c_double,                    # g_c
            ctypes.c_double,                    # rho_c
            ctypes.c_int,                       # n_steps_c
            ctypes.POINTER(ctypes.c_double),    # fair_disp_c (n_steps x 3 in C = 3 x n_steps in Fortran)
            ctypes.c_int,                       # n_ramp_c
            ctypes.c_int,                       # n_hold_c
            ctypes.c_int,                       # probe_node_c
            ctypes.POINTER(ctypes.c_double),    # out_fair_ten_n
            ctypes.POINTER(ctypes.c_double),    # out_anch_ten_n
            ctypes.POINTER(ctypes.c_double),    # out_node_z
            ctypes.c_char_p,                    # err_msg_c
            ctypes.c_int,                       # quiet_c
        ]
        self.lib.feam_run_trajectory.restype = ctypes.c_int

    def build_deck(
        self,
        props: dict[str, Any],
        num_elems: int,
        dt: float = 0.05,
        bottm_stiff: float = 3.0e6,
        t_init_n: float = 1.2e6,
        max_iter: int = 8000,
        eps: float = 5e-4,
    ) -> str:
        ax, ay, az = props["anch_xyz"]
        fx, fy, fz = props["fair_xyz0"]
        r_anch = math.hypot(ax, ay)
        ang_anch = math.degrees(math.atan2(ay, ax))
        dpth_anch = -az
        r_fair = math.hypot(fx, fy)
        ang_fair = math.degrees(math.atan2(fy, fx))
        drft_fair = -fz
        line_cd = 0.5 * props["rho"] * props["cd"] * props["diam"]

        return "\n".join([
            "---------------------- FEAMOORING FILE -----------------------------------------",
            "FEAMooring single-line continuous-contact benchmark deck",
            "---------------------- SIMULATION CONTROL --------------------------------------",
            "False         Echo         - Echo input data",
            f"{dt:.8f}      DT           - Integration time step (s)",
            "      1       NumLines     - Number of lines",
            f"   {int(num_elems):4d}       NumElem      - Number of cubic Hermite elements",
            f"{props['g']:.6f}      Gravity      - Gravitational acceleration (m/s^2)",
            f"{props['rho']:.4f}      WtrDens      - Water density (kg/m^3)",
            f"   {int(max_iter):4d}       MaxIter      - Maximum static iterations",
            f"  {eps:.2e}      Eps          - Static iteration tolerance",
            "---------------------- MOORING LINES 1 -----------------------------------------",
            f"  {props['ea']:.6e}    LEAStiff     - Axial stiffness (N)",
            f"  {props['mass_per_m']:.6f}    LMassDen     - Mass per unit length (kg/m)",
            f"  {props['disp_mass_per_m']:.6f}    LDMassDen    - Displaced mass per unit length (kg/m)",
            "  0.0           LineCI       - Fluid acceleration inertia coeff (0 in still water)",
            f"  {line_cd:.6f}    LineCD       - Transverse Morison drag coeff 0.5*rho*Cd*d (kg/m^2)",
            f"  {props['length_m']:.6f}    LUnstrLen    - Unstretched length (m)",
            f"  {bottm_stiff:.4e}    BottmStiff   - Quadratic seabed foundation stiffness (N/m^3)",
            f"  {r_anch:.6f}    LRadAnch     - Anchor radius (m)",
            f"  {ang_anch:.6f}    LAngAnch     - Anchor azimuth (deg)",
            f"  {dpth_anch:.6f}    LDpthAnch    - Anchor depth (m)",
            f"  {r_fair:.6f}    LRadFair     - Fairlead radius (m)",
            f"  {ang_fair:.6f}    LAngFair     - Fairlead azimuth (deg)",
            f"  {drft_fair:.6f}    LDrftFair    - Fairlead draft (m)",
            f"  {t_init_n:.6e}    Tension      - Initial top tension guess (N)",
            "  1.0E10        GSL21        - Fairlead coupling penalty stiffness X (N/m)",
            "  1.0E10        GSL22        - Fairlead coupling penalty stiffness Y (N/m)",
            "  1.0E10        GSL23        - Fairlead coupling penalty stiffness Z (N/m)",
            "---------------------- OUTPUT --------------------------------------------------",
            "False         SumPrint     - Print summary data",
            "          1   OutFile      - Output switch",
            "True          TabDelim     - Tab delimiters",
            "\"ES10.3E2\"    OutFmt       - Output format",
            "          0   TStart       - Start time",
            "              OutList      - Output channels",
            "\"FairT1, AnchT1\"",
            "END of input file",
            "--------------------------------------------------------------------------------",
            "",
        ])

    def run(self, *args: Any, t_init_n: float = 1.2e6, **kwargs: Any) -> dict[str, np.ndarray]:
        """Run the line; retry the static solve with other initial tensions if it does not converge."""
        error: Exception | None = None
        for guess in (t_init_n, *FEAM_TENSION_GUESSES_N):
            try:
                return self._run_once(*args, t_init_n=guess, **kwargs)
            except RuntimeError as exc:
                if "No Convergence" not in str(exc):
                    raise
                error = exc
        raise RuntimeError(f"FEAMooring static solve failed for all initial tensions: {error}")

    def _run_once(
        self,
        props: dict[str, Any],
        fair_disp: np.ndarray,
        num_elems: int = 80,
        dt: float = 0.05,
        substep: int = 1,
        bottm_stiff: float = 3.0e6,
        t_init_n: float = 1.2e6,
        n_ramp: int = 200,
        n_hold: int = 200,
        probe_node: int = 2,
    ) -> dict[str, np.ndarray]:
        fdisp = np.asarray(fair_disp, dtype=np.float64)
        n_orig = fdisp.shape[0]
        if substep > 1:
            t_orig = np.arange(n_orig, dtype=np.float64) * dt
            n_sub = (n_orig - 1) * substep + 1
            dt_sub = dt / float(substep)
            t_sub = np.arange(n_sub, dtype=np.float64) * dt_sub
            # C2 path: linear interpolation would give a staircase velocity and bias inertia loads
            fdisp_run = CubicSpline(t_orig, fdisp)(t_sub)
        else:
            dt_sub = dt
            fdisp_run = fdisp

        fdisp_run = np.ascontiguousarray(fdisp_run, dtype=np.float64)
        n_steps = int(fdisp_run.shape[0])
        deck = self.build_deck(
            props, num_elems=num_elems, dt=dt_sub, bottm_stiff=bottm_stiff, t_init_n=t_init_n
        )

        out_ften = np.zeros(n_steps, dtype=np.float64)
        out_aten = np.zeros(n_steps, dtype=np.float64)
        out_z = np.zeros(n_steps, dtype=np.float64)
        err_buf = ctypes.create_string_buffer(1025)

        with tempfile.NamedTemporaryFile("w", suffix=".dat", prefix="feam_", delete=False) as tf:
            tf.write(deck)
            tmp_path = tf.name

        try:
            raw_path = tmp_path.encode("utf-8")
            rc = self.lib.feam_run_trajectory(
                raw_path,
                ctypes.c_int(len(raw_path)),
                ctypes.c_double(dt_sub),
                ctypes.c_double(props["g"]),
                ctypes.c_double(props["rho"]),
                ctypes.c_int(n_steps),
                fdisp_run.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(n_ramp * substep),
                ctypes.c_int(n_hold * substep),
                ctypes.c_int(probe_node),
                out_ften.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_aten.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                err_buf,
                ctypes.c_int(1),
            )
            if rc != 0:
                msg = err_buf.value.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FEAMooring rc={rc}: {msg}")
        finally:
            for ext in ("", ".ech", ".sum", ".FEAM.sum"):
                p_rm = tmp_path + ext
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass

        if substep > 1:
            out_ften = out_ften[::substep]
            out_aten = out_aten[::substep]
            out_z = out_z[::substep]

        return {
            "fair_ten_kn": out_ften * 1e-3,
            "anch_ten_kn": out_aten * 1e-3,
            "td_node_z_m": out_z,
        }
