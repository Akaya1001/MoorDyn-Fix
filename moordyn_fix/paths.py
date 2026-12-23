"""Locations of compiled solver libraries, trajectories and results."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: Directory with the compiled solver libraries (see drivers/README.md).
LIB_DIR = Path(os.environ.get("MOORDYN_FIX_LIB", ROOT / "build"))
#: Directory with the platform trajectories (one .npz per mooring line).
TRAJ_DIR = Path(os.environ.get("MOORDYN_FIX_TRAJ", ROOT / "data" / "trajectories"))
RESULTS_DIR = Path(os.environ.get("MOORDYN_FIX_RESULTS", ROOT / "data" / "results"))
FIG_DIR = ROOT / "figures"

LIB_MDC_STOCK = LIB_DIR / "libmdc272_orig_driver.so"
LIB_MDC_CONTBED = LIB_DIR / "libmdc272_contbed_driver.so"
LIB_MDF_353 = LIB_DIR / "libmd353_fast_driver.so"
LIB_MDF_421 = LIB_DIR / "libmd421_fast_driver.so"
LIB_FEAM = LIB_DIR / "libfeam_fast_driver.so"
