#!/usr/bin/env python3
"""Plot Poisson solver benchmark CSV produced by ``benchmark``.

Usage:
    python scripts/plot_results.py [results/benchmark.csv]

Outputs (written next to the CSV):
    wallclock_vs_n.png   — log-log wall-clock time vs grid size
    speedup_bars.png     — GPU MG speedup vs CPU MG (OpenMP) and vs GPU Jacobi
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


METHOD_LABELS = {
    "cpu_gs": "CPU Gauss-Seidel",
    "cpu_mg_serial": "CPU Multigrid (1 thread)",
    "cpu_mg_omp": "CPU Multigrid (OpenMP)",
    "gpu_jacobi": "GPU Jacobi (naive)",
    "gpu_rbgs_shared": "GPU RBGS (shared mem)",
    "gpu_mg": "GPU Multigrid",
}

METHOD_COLORS = {
    "cpu_gs": "#4c78a8",
    "cpu_mg_serial": "#f58518",
    "cpu_mg_omp": "#e45756",
    "gpu_jacobi": "#72b7b2",
    "gpu_rbgs_shared": "#54a24b",
    "gpu_mg": "#b279a2",
}


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Drop skipped configs (no meaningful timing).
    if "skipped" in df.columns:
        df = df[df["skipped"] == 0].copy()
    return df


def plot_wallclock(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for method, label in METHOD_LABELS.items():
        sub = df[df["method"] == method].sort_values("grid_nominal")
        if sub.empty:
            continue
        ax.loglog(
            sub["grid_nominal"],
            sub["wall_ms_median"],
            marker="o",
            linewidth=2,
            label=label,
            color=METHOD_COLORS.get(method),
        )
    ax.set_xlabel("Grid size N (N x N)")
    ax.set_ylabel("Wall-clock time (ms, median of 5)")
    ax.set_title("Solver wall-clock time vs grid size")
    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def plot_speedups(df: pd.DataFrame, out: Path) -> None:
    sizes = sorted(df["grid_nominal"].unique())
    gpu_mg = df[df["method"] == "gpu_mg"].set_index("grid_nominal")
    cpu_omp = df[df["method"] == "cpu_mg_omp"].set_index("grid_nominal")
    gpu_jac = df[df["method"] == "gpu_jacobi"].set_index("grid_nominal")

    labels = []
    spd_vs_cpu = []
    spd_vs_jac = []

    for n in sizes:
        if n not in gpu_mg.index:
            continue
        t_gpu = float(gpu_mg.loc[n, "wall_ms_median"])
        if t_gpu <= 0:
            continue

        if n in cpu_omp.index:
            labels.append(str(n))
            spd_vs_cpu.append(float(cpu_omp.loc[n, "wall_ms_median"]) / t_gpu)
            if n in gpu_jac.index:
                spd_vs_jac.append(
                    float(gpu_jac.loc[n, "wall_ms_median"]) / t_gpu
                )
            else:
                spd_vs_jac.append(float("nan"))

    if not labels:
        print("no overlapping sizes for speedup chart; skipping")
        return

    import math

    x = list(range(len(labels)))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(
        [i - width / 2 for i in x],
        spd_vs_cpu,
        width,
        label="GPU MG vs CPU MG (OpenMP)",
        color="#b279a2",
    )
    # Only plot Jacobi bars where data exists.
    jac_x = []
    jac_y = []
    for i, y in enumerate(spd_vs_jac):
        if not math.isnan(y):
            jac_x.append(i + width / 2)
            jac_y.append(y)
    bars2 = ax.bar(
        jac_x,
        jac_y,
        width,
        label="GPU MG vs GPU Jacobi",
        color="#72b7b2",
    )

    ax.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Grid size N")
    ax.set_ylabel("Speedup (other / GPU MG)")
    ax.set_title("GPU Multigrid speedup")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", ls=":", alpha=0.6)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}x",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        default=str(
            Path(__file__).resolve().parent.parent / "results" / "benchmark.csv"
        ),
        help="Path to benchmark CSV (default: results/benchmark.csv)",
    )
    args = parser.parse_args(argv[1:])
    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        return 1

    df = load_csv(csv_path)
    if df.empty:
        print("CSV has no non-skipped rows", file=sys.stderr)
        return 1

    out_dir = csv_path.parent
    plot_wallclock(df, out_dir / "wallclock_vs_n.png")
    plot_speedups(df, out_dir / "speedup_bars.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
