"""Zip the code (no data, no .venv, no .env) to upload into the Colab notebook.

Usage:  python scripts\\pack_code.py          # -> pixeltutor_code.zip
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

from config import ROOT

FILES = ("app.py", "config.py", "requirements.txt")
FOLDERS = ("scripts", "src")


def main() -> None:
    out = ROOT / "pixeltutor_code.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        paths = [ROOT / f for f in FILES] + [p for d in FOLDERS for p in sorted((ROOT / d).rglob("*.py"))]
        for p in paths:
            if "__pycache__" not in p.parts:
                z.write(p, p.relative_to(ROOT).as_posix())  # forward slashes: unzips cleanly on Linux
                n += 1
    print(f"Wrote {out} ({n} files, {out.stat().st_size / 1e3:.0f} KB). Upload it in step 2 of the notebook.")


if __name__ == "__main__":
    main()
