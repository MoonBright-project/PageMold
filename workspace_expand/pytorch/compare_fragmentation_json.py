#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def format_bytes(num_bytes: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_summary(data: dict) -> dict:
    summary = data.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("missing summary in JSON")
    return summary


def get_int(summary: dict, key: str) -> int:
    value = summary.get(key, 0)
    return int(value) if value is not None else 0


def get_float(summary: dict, key: str) -> float:
    value = summary.get(key, 0.0)
    return float(value) if value is not None else 0.0


def compute_metrics(summary: dict) -> dict:
    peak_reserved = get_int(summary, "max_peak_reserved_bytes")
    peak_allocated = get_int(summary, "max_peak_allocated_bytes")
    remap_reserved = get_int(summary, "max_snapshot_remap_reserved_bytes")
    peak_inactive_split = get_int(summary, "max_peak_inactive_split_bytes")
    peak_internal_frag = get_int(summary, "max_peak_internal_fragmentation_bytes")
    peak_external_gap = max(peak_reserved - remap_reserved, 0)
    peak_external_gap_ratio = (peak_external_gap / peak_reserved) if peak_reserved > 0 else 0.0
    peak_reserved_over_allocated = max(peak_reserved - peak_allocated, 0)
    peak_reserved_over_allocated_ratio = (
        peak_reserved_over_allocated / peak_reserved if peak_reserved > 0 else 0.0
    )
    snapshot_enabled = remap_reserved > 0 or get_float(summary, "avg_snapshot_remap_efficiency") > 0.0
    return {
        "avg_memory_efficiency": get_float(summary, "avg_memory_efficiency"),
        "avg_peak_memory_efficiency": get_float(summary, "avg_peak_memory_efficiency"),
        "avg_snapshot_remap_efficiency": get_float(summary, "avg_snapshot_remap_efficiency"),
        "max_peak_allocated_bytes": peak_allocated,
        "max_peak_reserved_bytes": peak_reserved,
        "max_snapshot_remap_reserved_bytes": remap_reserved,
        "max_peak_inactive_split_bytes": peak_inactive_split,
        "max_peak_internal_fragmentation_bytes": peak_internal_frag,
        "peak_external_gap_bytes": peak_external_gap,
        "peak_external_gap_ratio": peak_external_gap_ratio,
        "peak_reserved_over_allocated_bytes": peak_reserved_over_allocated,
        "peak_reserved_over_allocated_ratio": peak_reserved_over_allocated_ratio,
        "snapshot_enabled": snapshot_enabled,
    }


def print_metrics(label: str, metrics: dict) -> None:
    print(label)
    print(f"  avg_memory_efficiency           = {metrics['avg_memory_efficiency'] * 100:.2f}%")
    print(f"  avg_peak_memory_efficiency      = {metrics['avg_peak_memory_efficiency'] * 100:.2f}%")
    print(f"  avg_snapshot_remap_efficiency   = {metrics['avg_snapshot_remap_efficiency'] * 100:.2f}%")
    print(f"  max_peak_allocated_bytes        = {format_bytes(metrics['max_peak_allocated_bytes'])}")
    print(f"  max_peak_reserved_bytes         = {format_bytes(metrics['max_peak_reserved_bytes'])}")
    print(
        "  max_snapshot_remap_reserved    = "
        f"{format_bytes(metrics['max_snapshot_remap_reserved_bytes'])}"
    )
    print(
        "  peak_external_gap              = "
        f"{format_bytes(metrics['peak_external_gap_bytes'])} "
        f"({metrics['peak_external_gap_ratio'] * 100:.2f}% of peak reserved)"
    )
    print(
        "  max_peak_inactive_split_bytes  = "
        f"{format_bytes(metrics['max_peak_inactive_split_bytes'])}"
    )
    print(
        "  max_peak_internal_frag_bytes   = "
        f"{format_bytes(metrics['max_peak_internal_fragmentation_bytes'])}"
    )
    print(
        "  peak_reserved_over_allocated   = "
        f"{format_bytes(metrics['peak_reserved_over_allocated_bytes'])} "
        f"({metrics['peak_reserved_over_allocated_ratio'] * 100:.2f}% of peak reserved)"
    )


def print_delta(native: dict, pagemold: dict) -> None:
    print("Delta (pagemold - native)")
    def pct(a: float, b: float) -> str:
        return f"{(b - a) * 100:.2f} pp"

    print(
        "  peak_reserved                  = "
        f"{format_bytes(pagemold['max_peak_reserved_bytes'] - native['max_peak_reserved_bytes'])}"
    )
    print(
        "  peak_allocated                 = "
        f"{format_bytes(pagemold['max_peak_allocated_bytes'] - native['max_peak_allocated_bytes'])}"
    )
    print(
        "  peak_external_gap              = "
        f"{format_bytes(pagemold['peak_external_gap_bytes'] - native['peak_external_gap_bytes'])}"
    )
    print(
        "  peak_reserved_over_allocated   = "
        f"{format_bytes(pagemold['peak_reserved_over_allocated_bytes'] - native['peak_reserved_over_allocated_bytes'])}"
    )
    print(
        "  peak_inactive_split            = "
        f"{format_bytes(pagemold['max_peak_inactive_split_bytes'] - native['max_peak_inactive_split_bytes'])}"
    )
    print(
        "  avg_peak_memory_efficiency     = "
        f"{pct(native['avg_peak_memory_efficiency'], pagemold['avg_peak_memory_efficiency'])}"
    )
    print(
        "  avg_snapshot_remap_efficiency  = "
        f"{pct(native['avg_snapshot_remap_efficiency'], pagemold['avg_snapshot_remap_efficiency'])}"
    )


def print_judgement(native: dict, pagemold: dict, threshold: float) -> None:
    print("Judgement")
    if native["snapshot_enabled"] and pagemold["snapshot_enabled"]:
        if pagemold["peak_external_gap_ratio"] <= threshold:
            print(
                "  pagemoldAsync is close to eliminating external fragmentation "
                f"under this workload (peak gap <= {threshold * 100:.2f}% of peak reserved)."
            )
        else:
            print(
                "  pagemoldAsync still shows meaningful non-remap gap "
                f"({pagemold['peak_external_gap_ratio'] * 100:.2f}% of peak reserved)."
            )
    else:
        print(
            "  snapshot-based remap estimates are disabled, so peak_external_gap is not a valid"
            " external-fragmentation signal for this comparison."
        )

    if pagemold["max_peak_inactive_split_bytes"] > 0:
        print("  inactive_split is non-zero under pagemoldAsync; that needs explanation.")
    else:
        print("  inactive_split is zero under pagemoldAsync.")

    if pagemold["peak_reserved_over_allocated_bytes"] < native["peak_reserved_over_allocated_bytes"]:
        print("  reserved-over-allocated slack improved versus native.")
    elif pagemold["peak_reserved_over_allocated_bytes"] == native["peak_reserved_over_allocated_bytes"]:
        print("  reserved-over-allocated slack is unchanged versus native.")
    else:
        print("  reserved-over-allocated slack regressed versus native.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fragmentation summaries from DenseNet JSON outputs.")
    parser.add_argument("--native", required=True, help="Path to native allocator JSON")
    parser.add_argument("--pagemold", required=True, help="Path to pagemoldAsync allocator JSON")
    parser.add_argument(
        "--external-gap-threshold",
        type=float,
        default=0.02,
        help="Treat pagemold as near-zero external fragmentation if peak gap ratio is <= threshold",
    )
    args = parser.parse_args()

    native_summary = get_summary(load_json(Path(args.native)))
    pagemold_summary = get_summary(load_json(Path(args.pagemold)))

    native_metrics = compute_metrics(native_summary)
    pagemold_metrics = compute_metrics(pagemold_summary)

    print_metrics("Native", native_metrics)
    print()
    print_metrics("pagemoldAsync", pagemold_metrics)
    print()
    print_delta(native_metrics, pagemold_metrics)
    print()
    print_judgement(native_metrics, pagemold_metrics, args.external_gap_threshold)


if __name__ == "__main__":
    main()
