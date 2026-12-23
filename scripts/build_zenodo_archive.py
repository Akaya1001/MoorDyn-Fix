"""Zip of the repository and the 50-line sample for Zenodo (written to dist/)."""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "MoorDyn-Fix_v1.0.0.zip"


def main() -> None:
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, check=True, capture_output=True, text=True)
    files = {ROOT / f for f in listed.stdout.splitlines()} | set((ROOT / "data" / "trajectories").glob("P[0-9][0-9].npz"))
    sample = [f for f in files if f.name.startswith("P") and f.suffix == ".npz"]
    if len(sample) != 50:
        raise SystemExit(f"expected 50 sample trajectories, found {len(sample)}")
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(f, Path("MoorDyn-Fix") / f.relative_to(ROOT))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
