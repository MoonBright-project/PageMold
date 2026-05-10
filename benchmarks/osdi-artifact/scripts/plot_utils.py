import csv
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_rows(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(
            (line for line in f if line.strip() and not line.startswith("BENCH_CONFIG"))
        )
        for row in reader:
            parsed: Dict[str, float] = {}
            for k, v in row.items():
                if v is None:
                    continue
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v  # size_mib header handling
            rows.append(parsed)
    return rows


def size_labels(size_mib_values: List[int]) -> List[str]:
    labels: List[str] = []
    for v in size_mib_values:
        if v >= 1024:
            if v % 1024 == 0:
                labels.append(f"{v // 1024}GB")
            else:
                labels.append(f"{v / 1024:.1f}GB")
        else:
            labels.append(f"{v}MB")
    return labels


def select_sizes(rows: List[Dict[str, float]], sizes_mib: List[int]) -> List[Dict[str, float]]:
    size_set = set(sizes_mib)
    selected = [r for r in rows if int(r["size_mib"]) in size_set]
    selected.sort(key=lambda r: int(r["size_mib"]))
    return selected


def grouped_bar(ax, labels, cuda_vals, osdi_vals, ylabel, log_scale=False):
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, cuda_vals, width=width, label="CUDA-VMM",
           color="#9FBCC0", edgecolor="black", linewidth=0.5)
    ax.bar(x + width / 2, osdi_vals, width=width, label="PageMold OSDI",
           color="#C8E6B8", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    if log_scale:
        ax.set_yscale("log")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
