#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
ITERS="${2:-100}"
WARMUP="${3:-10}"
MAX_MIB="${4:-2048}"
OUT_ROOT="${5:-benchmarks/osdi-artifact/results}"
FIG_ROOT="${6:-benchmarks/osdi-artifact/results/figures}"

BIN="${BUILD_DIR}/benchmarks/osdi-artifact/micro/unmap_latency"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CSV_OUT="${OUT_ROOT}/unmap_metrics.csv"

mkdir -p "${OUT_ROOT}" "${FIG_ROOT}"

cmake --build "${BUILD_DIR}" -j --target unmap_latency

echo "[unmap] collect"
"${BIN}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" 2>&1 | grep -v '^\[' | tee "${CSV_OUT}"

python3 "${SCRIPT_DIR}/plot_unmap.py" --input "${CSV_OUT}" --output "${FIG_ROOT}/unmap_latency.pdf"
echo "[unmap] done"
