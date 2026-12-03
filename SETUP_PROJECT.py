#!/usr/bin/env python3
"""Restore BandSync dependencies after the source bundle has been decoded."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"


def run(command: list[str], cwd: Path = ROOT) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def main() -> None:
    parser = argparse.ArgumentParser(description="Install dependencies for a decoded BandSync project")
    parser.add_argument(
        "--with-frontend",
        action="store_true",
        help="also run npm install; requires access to a configured npm registry",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="install Python test and lint dependencies",
    )
    args = parser.parse_args()

    if not VENV.exists():
        run([sys.executable, "-m", "venv", str(VENV)])
    python = str(venv_python())
    requirement = ".[dev]" if args.dev else "."
    run([python, "-m", "pip", "install", "-e", requirement])

    if args.with_frontend:
        npm = shutil.which("npm")
        if npm is None:
            raise SystemExit("npm was not found. Install Node.js or omit --with-frontend.")
        run([npm, "install", "--no-audit", "--no-fund"], ROOT / "frontend")

    print("BandSync dependency restoration completed.")
    print(f"Backend: {python} -m uvicorn backend.app.main:app --reload")
    if args.with_frontend:
        print("Frontend: cd frontend && npm run dev")


if __name__ == "__main__":
    main()
