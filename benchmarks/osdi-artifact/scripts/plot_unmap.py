import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from plot_utils import grouped_bar, load_rows, select_sizes, size_labels


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot unmap latency figure from measured CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=root.parent / "results" / "unmap_metrics.csv",
        help="Input CSV from bench_vmm_unmap",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "unmap_latency.pdf",
        help="Output figure path",
    )
    args = parser.parse_args()

    plt.style.use(str(root / "style.mplstyle"))
    rows = load_rows(args.input)
    selected = select_sizes(rows, [2, 16, 64, 128, 256, 512, 1024, 2048])
    labels = size_labels([int(r["size_mib"]) for r in selected])
    cuda_vals = [r["cuda_unmap_mean_us"] for r in selected]
    osdi_vals = [r["osdi_unmap_mean_us"] for r in selected]

    fig, ax = plt.subplots(figsize=(3.325, 2.0))
    grouped_bar(ax, labels, cuda_vals, osdi_vals, "Unmap latency (us)", log_scale=True)
    ax.set_xlabel("Unmapped memory size")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, frameon=False)
    fig.subplots_adjust(top=0.78, bottom=0.2, left=0.16, right=0.98)
    fig.savefig(args.output, dpi=400)


if __name__ == "__main__":
    main()
