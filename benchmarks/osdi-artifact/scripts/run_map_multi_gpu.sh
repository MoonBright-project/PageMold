#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
ITERS="${2:-100}"
WARMUP="${3:-10}"
GPUS="${4:-4}"
MAX_MIB="${5:-2048}"
OUT_ROOT="${6:-benchmarks/osdi-artifact/results}"
FIG_ROOT="${7:-benchmarks/osdi-artifact/results/figures}"

BIN="${BUILD_DIR}/benchmarks/osdi-artifact/micro/map_multi_gpu_sweep"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CSV_OUT="${OUT_ROOT}/map_multi_gpu_metrics.csv"

mkdir -p "${OUT_ROOT}" "${FIG_ROOT}"

cmake --build "${BUILD_DIR}" -j --target map_multi_gpu_sweep

echo "[map_multi_gpu] collect gpus=${GPUS}"
env PAGEMOLD_ALLOW_LARGE_PFN_HANDLE=1 "${BIN}" "${ITERS}" "${WARMUP}" "${GPUS}" "${MAX_MIB}" 2>&1 | grep -v '^\[' | tee "${CSV_OUT}"

python3 "${SCRIPT_DIR}/plot_map_multi_gpu.py" --input "${CSV_OUT}" --output "${FIG_ROOT}/map_multi_gpu_latency.pdf"
echo "[map_multi_gpu] done"
