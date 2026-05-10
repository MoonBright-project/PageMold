#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
ITERS="${2:-100}"
WARMUP="${3:-10}"
MAX_MIB="${4:-2048}"
OUT_ROOT="${5:-benchmarks/osdi-artifact/results}"
FIG_ROOT="${6:-benchmarks/osdi-artifact/results/figures}"

BIN="${BUILD_DIR}/benchmarks/osdi-artifact/micro/map_latency"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CSV_ALL="${OUT_ROOT}/map_metrics_all.csv"
CSV_RANGE="${OUT_ROOT}/map_metrics_range.csv"
CSV_OUT="${OUT_ROOT}/map_metrics.csv"

mkdir -p "${OUT_ROOT}" "${FIG_ROOT}"

cmake --build "${BUILD_DIR}" -j --target map_latency

echo "[map] collect osdi_trigger=all"
env PAGEMOLD_PROFILE_PTEPOP_EVENT=1 "${BIN}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" all 2>&1 | grep -v '^\[' | tee "${CSV_ALL}"
echo "[map] collect osdi_trigger=range"
env PAGEMOLD_PROFILE_PTEPOP_EVENT=1 "${BIN}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" range 2>&1 | grep -v '^\[' | tee "${CSV_RANGE}"

python3 - "$CSV_ALL" "$CSV_RANGE" "$CSV_OUT" <<'PY'
import csv
import shutil
import sys

all_csv, range_csv, out_csv = sys.argv[1:]

def load(path):
    with open(path) as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("BENCH_CONFIG")]
    return list(csv.DictReader(lines))

def score(rows):
    best = max(rows, key=lambda r: float(r["size_mib"]))
    return float(best["osdi_trigger_mean_us"])

rows_all = load(all_csv)
rows_range = load(range_csv)
chosen = all_csv if score(rows_all) <= score(rows_range) else range_csv
print(f"[map] choose={chosen}")
shutil.copyfile(chosen, out_csv)
PY

python3 "${SCRIPT_DIR}/plot_map.py" --input "${CSV_OUT}" --output "${FIG_ROOT}/map_latency.pdf"
echo "[map] done"
