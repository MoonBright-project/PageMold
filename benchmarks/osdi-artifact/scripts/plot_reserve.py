import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from plot_utils import grouped_bar, load_rows, size_labels


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot reserve latency figure from measured CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=root.parent / "results" / "reserve_metrics.csv",
        help="Input CSV from bench_vmm_reserve",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "reserve_latency.pdf",
        help="Output figure path",
    )
    args = parser.parse_args()

    plt.style.use(str(root / "style.mplstyle"))
    rows = load_rows(args.input)
    rows.sort(key=lambda r: int(r["size_mib"]))
    labels = size_labels([int(r["size_mib"]) for r in rows])
    cuda_vals = [r["cuda_reserve_mean_us"] for r in rows]
    osdi_vals = [r["osdi_reserve_mean_us"] for r in rows]

    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    grouped_bar(ax, labels, cuda_vals, osdi_vals, "Reserve latency (us)", log_scale=False)
    ax.set_xlabel("Reserved memory size")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False)
    fig.subplots_adjust(top=0.78, bottom=0.22, left=0.16, right=0.98)
    fig.savefig(args.output, dpi=400)


if __name__ == "__main__":
    main()
