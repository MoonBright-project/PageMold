#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
ITERS="${2:-100}"
WARMUP="${3:-10}"
MAX_MIB="${4:-2048}"
OUT_ROOT="${5:-benchmarks/osdi-artifact/results}"
FIG_ROOT="${6:-benchmarks/osdi-artifact/results/figures}"

BIN="${BUILD_DIR}/benchmarks/osdi-artifact/micro/reserve_latency"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CSV_OUT="${OUT_ROOT}/reserve_metrics.csv"

mkdir -p "${OUT_ROOT}" "${FIG_ROOT}"

cmake --build "${BUILD_DIR}" -j --target reserve_latency

echo "[reserve] collect"
"${BIN}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" 2>&1 | grep -v '^\[' | tee "${CSV_OUT}"

python3 "${SCRIPT_DIR}/plot_reserve.py" --input "${CSV_OUT}" --output "${FIG_ROOT}/reserve_latency.pdf"
echo "[reserve] done"
