"""Read OpenFAST binary output files (.outb) with FileID=4 format."""

from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd


def read_openfast_outb(
    filepath: str, t_start: float = 600.0
) -> tuple[pd.DataFrame, dict]:
    """Read an OpenFAST .outb binary file and return a DataFrame.

    Args:
        filepath: Path to the .outb file.
        t_start: Discard data before this time [s] to remove transients.

    Returns:
        (DataFrame with Time + all channels, metadata dict)
    """
    with open(filepath, "rb") as f:
        file_id = struct.unpack("h", f.read(2))[0]
        if file_id != 4:
            raise ValueError(f"Unsupported FileID {file_id}, expected 4")

        n_char = struct.unpack("h", f.read(2))[0]
        n_chan = struct.unpack("i", f.read(4))[0]
        n_t = struct.unpack("i", f.read(4))[0]
        time_out1 = struct.unpack("d", f.read(8))[0]
        time_incr = struct.unpack("d", f.read(8))[0]

        scale = np.array(struct.unpack(f"{n_chan}f", f.read(4 * n_chan)))
        offset = np.array(struct.unpack(f"{n_chan}f", f.read(4 * n_chan)))

        desc_len = struct.unpack("i", f.read(4))[0]
        f.read(desc_len)  # description string, not needed

        raw_names = f.read(n_char * (n_chan + 1))
        names = [
            raw_names[i * n_char : (i + 1) * n_char].decode("latin-1").strip()
            for i in range(n_chan + 1)
        ]

        raw_units = f.read(n_char * (n_chan + 1))
        units = [
            raw_units[i * n_char : (i + 1) * n_char].decode("latin-1").strip()
            for i in range(n_chan + 1)
        ]

        raw_data = np.frombuffer(f.read(n_chan * n_t * 2), dtype=np.int16).reshape(
            n_t, n_chan
        )

    data = (raw_data - offset) / scale
    time = time_out1 + np.arange(n_t) * time_incr

    # Channel names[0] is "Time", data columns are channels 1..n_chan
    # Deduplicate column names by appending _2, _3, etc.
    columns = names[1:]
    seen: dict[str, int] = {}
    unique_columns = []
    for c in columns:
        if c in seen:
            seen[c] += 1
            unique_columns.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 1
            unique_columns.append(c)

    df = pd.DataFrame(data, columns=unique_columns)
    df.insert(0, "Time", time)

    # Discard transient
    if t_start > 0:
        df = df[df["Time"] >= t_start].reset_index(drop=True)

    metadata = {
        "n_chan": n_chan,
        "n_t": n_t,
        "dt": time_incr,
        "t0": time_out1,
        "channel_names": names,
        "channel_units": units,
    }
    return df, metadata


def parse_filename(filename: str) -> dict:
    """Extract simulation parameters from an OpenFAST output filename.

    Example: 'URef_10_WaveMod_2_WindD_m22d5_WaveHs_2_WaveTp_6_QTF_1_caseno_0_Turbine_0'
    Returns: {'URef': 10.0, 'WindD': -22.5, 'WaveMod': 2, ...}
    """
    stem = Path(filename).stem.split(".")[0]  # strip .outb or .sum etc.

    result = {}
    pairs = re.findall(r"([A-Za-z]+)_([^_]+(?:d[0-9]+)?)", stem)
    for key, val in pairs:
        val = val.replace("d", ".").replace("m", "-", 1) if "d" in val or val.startswith("m") else val
        try:
            result[key] = float(val) if "." in val else int(val)
        except ValueError:
            result[key] = val

    # Stage R encodes two numbers in the token: Rel_<tag>_<design_id>. The generic
    # pair pattern above captures only the tag; the design ID is needed so all cases
    # of a design stay on one side (train or val) without split leakage.
    m = re.search(r"_Rel_(\d+)_(\d+)_", stem)
    if m:
        result["Rel"] = int(m.group(1))
        result["RelId"] = int(m.group(2))

    return result
