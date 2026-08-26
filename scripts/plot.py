#!/usr/bin/env python3
"""Plotting helpers for Poisson solver results (skeleton).

Reads benchmark/solver CSV output from ``results/`` and produces plots.
No plotting logic is implemented yet.

Usage (planned):
    python scripts/plot.py results/benchmark.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main(argv: list[str]) -> int:
    csv_path = Path(argv[1]) if len(argv) > 1 else RESULTS_DIR / "benchmark.csv"
    print(f"plot.py skeleton — would plot: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
