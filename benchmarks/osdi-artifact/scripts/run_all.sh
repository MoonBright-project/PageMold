#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
ITERS="${2:-100}"
WARMUP="${3:-10}"
MAX_MIB="${4:-2048}"
OUT_ROOT="${5:-benchmarks/osdi-artifact/results}"
FIG_ROOT="${6:-benchmarks/osdi-artifact/results/figures}"
GPUS="${7:-4}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "${OUT_ROOT}" "${FIG_ROOT}"

echo "== OSDI paper figure reproduction =="
echo "build_dir=${BUILD_DIR}"
echo "results=${OUT_ROOT}"
echo "figures=${FIG_ROOT}"

echo "[1/5] map"
"${SCRIPT_DIR}/run_map.sh" "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" "${OUT_ROOT}" "${FIG_ROOT}"

echo "[2/5] reserve"
"${SCRIPT_DIR}/run_reserve.sh" "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" "${OUT_ROOT}" "${FIG_ROOT}"

echo "[3/5] create"
"${SCRIPT_DIR}/run_create.sh" "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "256" "${OUT_ROOT}" "${FIG_ROOT}"

echo "[4/5] unmap"
"${SCRIPT_DIR}/run_unmap.sh" "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" "${OUT_ROOT}" "${FIG_ROOT}"

echo "[5/5] map_multi_gpu"
"${SCRIPT_DIR}/run_map_multi_gpu.sh" "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "${GPUS}" "${MAX_MIB}" "${OUT_ROOT}" "${FIG_ROOT}"

echo "[PASS] OSDI paper figures completed"
