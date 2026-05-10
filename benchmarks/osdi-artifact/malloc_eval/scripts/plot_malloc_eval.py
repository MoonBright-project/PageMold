#!/usr/bin/env python3
"""
Plot cudaMalloc vs PageMold replay results for the paper figure.

Usage:
    python plot_malloc_eval.py --results-dir replay_results/ --output figure.pdf
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(results_dir: Path):
    rows = []
    for csv_file in sorted(results_dir.glob("**/*.csv")):
        with open(csv_file) as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    row["num_allocs"] = int(row["num_allocs"])
                    row["cuda_avg_us"] = float(row["cuda_avg_us"])
                    row["pm_avg_us"] = float(row["pm_avg_us"])
                    row["speedup"] = float(row["speedup"])
                    if row["num_allocs"] > 0:
                        rows.append(row)
                except (ValueError, KeyError):
                    continue
    return rows


def plot_speedup_sorted(rows, output_path: str):
    rows_sorted = sorted(rows, key=lambda r: r["speedup"])
    speedups = [r["speedup"] for r in rows_sorted]
    x = np.arange(len(speedups))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x, speedups, width=1.0, color="steelblue", edgecolor="none")
    ax.axhline(y=1.0, color="red", linestyle="--", linewidth=0.8, label="1x (break-even)")
    ax.set_xlabel("Test cases (sorted by speedup)")
    ax.set_ylabel("Speedup (cudaMalloc / PageMold)")
    ax.set_title(f"Allocation Latency: cudaMalloc vs PageMold ({len(rows)} test cases)")
    ax.legend()
    ax.set_xlim(-0.5, len(speedups) - 0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {output_path}")


def plot_latency_comparison(rows, output_path: str):
    rows_sorted = sorted(rows, key=lambda r: r["cuda_avg_us"], reverse=True)
    x = np.arange(len(rows_sorted))
    cuda_vals = [r["cuda_avg_us"] for r in rows_sorted]
    pm_vals = [r["pm_avg_us"] for r in rows_sorted]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(x, cuda_vals, ".", markersize=3, color="red", alpha=0.6, label="cudaMalloc")
    ax.semilogy(x, pm_vals, ".", markersize=3, color="steelblue", alpha=0.6, label="PageMold")
    ax.set_xlabel("Test cases (sorted by cudaMalloc latency)")
    ax.set_ylabel("Avg allocation latency (us, log scale)")
    ax.set_title(f"Per-call Allocation Latency ({len(rows)} test cases)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {output_path}")


def print_summary(rows):
    speedups = [r["speedup"] for r in rows]
    print(f"\nSummary ({len(rows)} test cases):")
    print(f"  Speedup: min={min(speedups):.2f}x  max={max(speedups):.2f}x  "
          f"mean={np.mean(speedups):.2f}x  median={np.median(speedups):.2f}x")
    faster = sum(1 for s in speedups if s > 1.0)
    print(f"  PageMold faster: {faster}/{len(rows)} ({100*faster/len(rows):.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Plot malloc eval results")
    parser.add_argument("--results-dir", required=True, help="Directory with per-benchmark CSV results")
    parser.add_argument("--output", default="malloc_eval_speedup.pdf", help="Output figure path")
    args = parser.parse_args()

    rows = load_results(Path(args.results_dir))
    if not rows:
        print("No results found.")
        return 1

    print_summary(rows)
    plot_speedup_sorted(rows, args.output)

    latency_path = args.output.replace(".pdf", "_latency.pdf").replace(".png", "_latency.png")
    plot_latency_comparison(rows, latency_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
