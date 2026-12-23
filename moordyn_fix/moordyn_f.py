"""ctypes runner for MoorDyn-F (OpenFAST C binding) and MoorDyn input-file editing."""
from __future__ import annotations

import ctypes
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from .paths import LIB_MDF_421 as DEFAULT_SO


class MoorDynFastRunner:
    """Thread/process-local wrapper around the compiled MoorDyn-F driver.

    Note: MoorDyn Fortran C-binding stores module-level global state, so each
    OS process must run only one trajectory at a time.
    """

    def __init__(self, so_path: str | Path = DEFAULT_SO):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.md_run_trajectory.argtypes = [
            ctypes.c_char_p,                    # md_input_null_sep
            ctypes.c_int,                       # input_len
            ctypes.c_double,                    # dt
            ctypes.c_float,                     # g
            ctypes.c_float,                     # rho
            ctypes.c_float,                     # depth
            ctypes.POINTER(ctypes.c_float),     # ptfm_init (6)
            ctypes.c_int,                       # interp_order
            ctypes.c_int,                       # n_steps
            ctypes.POINTER(ctypes.c_float),     # pos
            ctypes.POINTER(ctypes.c_float),     # vel
            ctypes.POINTER(ctypes.c_float),     # acc
            ctypes.c_int,                       # n_ramp
            ctypes.c_int,                       # n_hold
            ctypes.c_int,                       # max_chans
            ctypes.POINTER(ctypes.c_float),     # out_outputs
            ctypes.POINTER(ctypes.c_float),     # out_forces (or NULL)
            ctypes.POINTER(ctypes.c_int),       # out_num_chans
            ctypes.c_char_p,                    # out_chan_names
            ctypes.c_char_p,                    # err_msg
            ctypes.c_int,                       # quiet
        ]
        self.lib.md_run_trajectory.restype = ctypes.c_int

    def run(
        self,
        md_lines: Sequence[str],
        pos: np.ndarray,
        dt: float = 0.05,
        vel: np.ndarray | None = None,
        acc: np.ndarray | None = None,
        g: float = 9.81,
        rho: float = 1025.0,
        depth: float = 200.0,
        ptfm_init: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        interp_order: int = 1,
        n_ramp: int = 400,
        n_hold: int = 400,
        max_chans: int = 16,
        return_forces: bool = False,
        quiet: int = 1,
    ) -> dict:
        pos_f = np.ascontiguousarray(pos, dtype=np.float32)
        n_steps = pos_f.shape[0]
        if pos_f.shape != (n_steps, 6):
            raise ValueError(f"Expected pos shape (N, 6), got {pos_f.shape}")

        if vel is None:
            vel_f = np.ascontiguousarray(np.gradient(pos_f.astype(np.float64), dt, axis=0), dtype=np.float32)
        else:
            vel_f = np.ascontiguousarray(vel, dtype=np.float32)

        if acc is None:
            acc_f = np.ascontiguousarray(np.gradient(vel_f.astype(np.float64), dt, axis=0), dtype=np.float32)
        else:
            acc_f = np.ascontiguousarray(acc, dtype=np.float32)

        joined = "\x00".join(line.rstrip("\r\n") for line in md_lines)
        raw_bytes = joined.encode("utf-8")
        buf_in = ctypes.create_string_buffer(raw_bytes)  # includes trailing \0

        init_arr = (ctypes.c_float * 6)(*[float(v) for v in ptfm_init])
        out_outputs = np.zeros((n_steps, max_chans), dtype=np.float32)
        out_forces = np.zeros((n_steps, 6), dtype=np.float32) if return_forces else None
        num_chans = ctypes.c_int(0)
        chan_names_buf = ctypes.create_string_buffer(100001)
        err_msg_buf = ctypes.create_string_buffer(1025)

        rc = self.lib.md_run_trajectory(
            ctypes.cast(buf_in, ctypes.c_char_p),
            ctypes.c_int(len(raw_bytes)),
            ctypes.c_double(dt),
            ctypes.c_float(g),
            ctypes.c_float(rho),
            ctypes.c_float(depth),
            init_arr,
            ctypes.c_int(interp_order),
            ctypes.c_int(n_steps),
            pos_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vel_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            acc_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(n_ramp),
            ctypes.c_int(n_hold),
            ctypes.c_int(max_chans),
            out_outputs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_forces.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if return_forces else ctypes.POINTER(ctypes.c_float)(),
            ctypes.byref(num_chans),
            chan_names_buf,
            err_msg_buf,
            ctypes.c_int(quiet),
        )
        if rc != 0:
            msg = err_msg_buf.value.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"MoorDyn error rc={rc}: {msg}")

        nc = num_chans.value
        names = chan_names_buf.value.decode("utf-8", errors="replace").split()[:nc]
        res = {
            "channels": names,
            "outputs": out_outputs[:, :nc].copy(),
        }
        if return_forces:
            res["forces"] = out_forces
        return res


def extract_ptfm_kinematics(df, dt: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (N, 6) pos, vel, acc arrays from an OpenFAST DataFrame (degrees -> radians!)."""
    pos = np.column_stack([
        df["PtfmSurge"].to_numpy(dtype=np.float64),
        df["PtfmSway"].to_numpy(dtype=np.float64),
        df["PtfmHeave"].to_numpy(dtype=np.float64),
        np.deg2rad(df["PtfmRoll"].to_numpy(dtype=np.float64)),
        np.deg2rad(df["PtfmPitch"].to_numpy(dtype=np.float64)),
        np.deg2rad(df["PtfmYaw"].to_numpy(dtype=np.float64)),
    ])
    vel = np.gradient(pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    return pos.astype(np.float32), vel.astype(np.float32), acc.astype(np.float32)


def modify_moordyn_lines(
    raw_lines: Sequence[str],
    num_segs: int | dict[int, int] | None = None,
    dtM: float | None = None,
    kb: float | None = None,
    cb: float | None = None,
    single_line: int | None = None,
    dtout: float = 9999.0,
    extra_options: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Parse and rewrite a MoorDyn v2 input file for full 3-line or isolated 1-line runs.

    Returns (modified_lines, env_dict) where env_dict has g, rho, depth.
    """
    types_hdr: list[str] = []
    types_rows: dict[str, str] = {}
    points_hdr: list[str] = []
    points_rows: dict[int, tuple[str, list[str]]] = {}
    lines_hdr: list[str] = []
    lines_rows: list[tuple[int, str, int, int, float, int, list[str]]] = []
    options_rows: list[str] = []
    outputs_rows: list[str] = []
    header_line = "MoorDyn v2 Input File"

    section = "top"
    for raw in raw_lines:
        s = raw.rstrip("\r\n")
        u = s.upper()
        if section == "top" and s.strip():
            header_line = s
            section = "top_done"
            continue
        if "---" in s:
            if "LINE TYPES" in u:
                section = "types"
                continue
            if "POINTS" in u:
                section = "points"
                continue
            if "LINES" in u:
                section = "lines"
                continue
            if "OPTIONS" in u:
                section = "options"
                continue
            if "OUTPUTS" in u:
                section = "outputs"
                continue
            if "END" in u or "NEED THIS" in u:
                section = "end"
                continue
        if s.strip().startswith("END"):
            section = "end"
            continue

        tok = s.split()
        if not tok:
            continue

        if section == "types":
            if tok[0].startswith(("TypeName", "(name)")):
                types_hdr.append(s)
            else:
                types_rows[tok[0]] = s
        elif section == "points":
            if tok[0] in ("ID", "(-)"):
                points_hdr.append(s)
            elif tok[0].isdigit():
                points_rows[int(tok[0])] = (s, tok)
        elif section == "lines":
            if tok[0] in ("ID", "(-)"):
                lines_hdr.append(s)
            elif tok[0].isdigit():
                lid = int(tok[0])
                ltype = tok[1]
                att_a = int(tok[2])
                att_b = int(tok[3])
                ulen = float(tok[4])
                nsegs = int(tok[5])
                lines_rows.append((lid, ltype, att_a, att_b, ulen, nsegs, tok))
        elif section == "options":
            options_rows.append(s)
        elif section == "outputs":
            outputs_rows.append(s)

    env = {"g": 9.81, "rho": 1025.0, "depth": 200.0}
    new_options = []
    seen_keys = set()
    for s in options_rows:
        tok = s.split()
        if len(tok) >= 2:
            key = tok[1].lower()
            val = tok[0]
            if key == "g":
                env["g"] = float(val)
            elif key in ("rho", "rhow"):
                env["rho"] = float(val)
            elif key in ("depth", "wtrdpth", "wtrdepth"):
                env["depth"] = float(val)
            if dtM is not None and key == "dtm":
                s = f"{dtM:.10g}            dtM"
            elif kb is not None and key in ("kb", "kbot"):
                s = f"{kb:.10g}        kb"
            elif cb is not None and key in ("cb", "cbot"):
                s = f"{cb:.10g}         cb"
            elif key == "dtout":
                s = f"{dtout:.10g}           dtout"
            if extra_options and tok[1] in extra_options:
                s = f"{extra_options[tok[1]]}   {tok[1]}"
                seen_keys.add(tok[1])
        new_options.append(s)

    if extra_options:
        for k, v in extra_options.items():
            if k not in seen_keys:
                new_options.append(f"{v}   {k}")

    out: list[str] = [header_line]
    out.append("---------------------- LINE TYPES --------------------------------------------------")
    out.extend(types_hdr)

    if single_line is not None:
        sel = [r for r in lines_rows if r[0] == single_line]
        if len(sel) != 1:
            raise ValueError(f"Line {single_line} not found in MoorDyn file")
        _, ltype, att_a, att_b, ulen, nsegs, tok = sel[0]
        if isinstance(num_segs, dict):
            nsegs_new = num_segs.get(single_line, nsegs)
        elif num_segs is not None:
            nsegs_new = int(num_segs)
        else:
            nsegs_new = nsegs

        out.append(types_rows[ltype])
        out.append("---------------------- POINTS -------------------------------------------------------")
        out.extend(points_hdr)
        # Renumber AttachA -> 1, AttachB -> 2
        for new_pid, old_pid in ((1, att_a), (2, att_b)):
            _, ptok = points_rows[old_pid]
            out.append(f"{new_pid}   " + "   ".join(ptok[1:]))
        out.append("---------------------- LINES --------------------------------------------------------")
        out.extend(lines_hdr)
        rest = " ".join(tok[6:]) if len(tok) > 6 else "-"
        out.append(f"1    {ltype}           1       2      {ulen:.6f}     {nsegs_new}       {rest}")
        out.append("---------------------- OPTIONS ------------------------------------------------------")
        out.extend(new_options)
        out.append("----------------------- OUTPUTS -----------------------------------------------------")
        out.extend(["FairTen1", "AnchTen1"])
    else:
        for r in lines_rows:
            if r[1] in types_rows:
                # preserve unique types in order
                pass
        for tline in types_rows.values():
            out.append(tline)
        out.append("---------------------- POINTS -------------------------------------------------------")
        out.extend(points_hdr)
        for pid in sorted(points_rows):
            out.append(points_rows[pid][0])
        out.append("---------------------- LINES --------------------------------------------------------")
        out.extend(lines_hdr)
        for lid, ltype, att_a, att_b, ulen, nsegs, tok in lines_rows:
            if isinstance(num_segs, dict):
                nsegs_new = num_segs.get(lid, nsegs)
            elif num_segs is not None:
                nsegs_new = int(num_segs)
            else:
                nsegs_new = nsegs
            rest = " ".join(tok[6:]) if len(tok) > 6 else "-"
            out.append(f"{lid}    {ltype}           {att_a}       {att_b}      {ulen:.6f}     {nsegs_new}       {rest}")
        out.append("---------------------- OPTIONS ------------------------------------------------------")
        out.extend(new_options)
        out.append("----------------------- OUTPUTS -----------------------------------------------------")
        out.extend(outputs_rows if outputs_rows else ["FairTen1", "FairTen2", "FairTen3", "AnchTen1", "AnchTen2", "AnchTen3"])

    out.append("END")
    out.append("--------------------- need this line ------------------------------------------------")
    return out, env
