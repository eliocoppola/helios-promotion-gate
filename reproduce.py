"""Single-command reproduction script for tests and the 200,000-item promotion gate benchmark.

Usage:
  python -B reproduce.py            # run full unit tests + full 200,000-item benchmark (2,000 series/cell)
  python -B reproduce.py --quick    # run full unit tests + fast smoke run (200 series/cell)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce Helios Promotion Gate tests and benchmark")
    ap.add_argument("--quick", action="store_true", help="run 200 series/cell instead of 2,000")
    ap.add_argument("--out", default="benchmark_output", help="output directory for report.json and report.md")
    args = ap.parse_args()

    print("=== Step 1: Running unit test suite ===", flush=True)
    rc = subprocess.call(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"],
        cwd=ROOT,
    )
    if rc != 0:
        return rc

    print("\n=== Step 2: Running 200,000-item exact-truth benchmark ===", flush=True)
    if args.quick:
        print("Note: --quick uses 200 series/cell for smoke testing; full kill-criteria enforcement uses 2,000 series.", flush=True)
    cmd = [
        sys.executable, "-B", "-m", "helios_gate.benchmark_gate",
        "--out", args.out,
        "--series", "200" if args.quick else "2000",
    ]
    if not args.quick:
        cmd.append("--enforce-kill-criteria")
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
