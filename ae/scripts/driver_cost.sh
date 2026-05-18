#!/usr/bin/env bash
#
# OSDI'26 AE — Claim C1: map / unmap / reserve / create driver-cost microbenchmarks.
#
# Thin entry point referenced by OSDI-26-AE/README.md. Forwards to the real
# per-primitive scripts under benchmarks/osdi-artifact/scripts/.
#
# Usage:
#   bash ae/scripts/driver_cost.sh [build_dir] [iters] [warmup] [max_mib] \
#                                  [out_root] [fig_root]
#
# Defaults match benchmarks/osdi-artifact/scripts/run_all.sh.

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
IMPL_DIR="${REPO_ROOT}/benchmarks/osdi-artifact/scripts"

BUILD_DIR="${1:-build}"
ITERS="${2:-100}"
WARMUP="${3:-10}"
MAX_MIB="${4:-2048}"
OUT_ROOT="${5:-benchmarks/osdi-artifact/results}"
FIG_ROOT="${6:-benchmarks/osdi-artifact/results/figures}"

mkdir -p "${OUT_ROOT}" "${FIG_ROOT}"

echo "[driver_cost] map"
"${IMPL_DIR}/run_map.sh"     "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" "${OUT_ROOT}" "${FIG_ROOT}"

echo "[driver_cost] unmap"
"${IMPL_DIR}/run_unmap.sh"   "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" "${OUT_ROOT}" "${FIG_ROOT}"

echo "[driver_cost] reserve"
"${IMPL_DIR}/run_reserve.sh" "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "${MAX_MIB}" "${OUT_ROOT}" "${FIG_ROOT}"

echo "[driver_cost] create"
"${IMPL_DIR}/run_create.sh"  "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "256"        "${OUT_ROOT}" "${FIG_ROOT}"

echo "[driver_cost] done — figures under ${FIG_ROOT}"
