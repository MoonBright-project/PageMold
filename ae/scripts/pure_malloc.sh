#!/usr/bin/env bash
#
# OSDI'26 AE — Claim C1 (cont.): cudaMalloc vs. PageMold pure-malloc sweep
# from 2 MB to 2 GB.
#
# Forwards to the malloc_latency micro binary built under
# benchmarks/osdi-artifact/micro/.
#
# Usage:
#   bash ae/scripts/pure_malloc.sh [build_dir] [iters] [warmup] \
#                                  [min_mib] [max_mib] [out_root]

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${1:-build}"
ITERS="${2:-100}"
WARMUP="${3:-10}"
MIN_MIB="${4:-2}"
MAX_MIB="${5:-2048}"
OUT_ROOT="${6:-benchmarks/osdi-artifact/results}"

BIN="${BUILD_DIR}/benchmarks/osdi-artifact/micro/malloc_latency"

mkdir -p "${OUT_ROOT}"

cmake --build "${BUILD_DIR}" -j --target malloc_latency

MIN_BYTES=$(( MIN_MIB * 1024 * 1024 ))
MAX_BYTES=$(( MAX_MIB * 1024 * 1024 ))

CSV_OUT="${OUT_ROOT}/pure_malloc.csv"

echo "[pure_malloc] sweep ${MIN_MIB} MiB .. ${MAX_MIB} MiB, iters=${ITERS} warmup=${WARMUP}"
"${BIN}" \
    --mode both \
    --iters "${ITERS}" \
    --warmup "${WARMUP}" \
    --min-bytes "${MIN_BYTES}" \
    --max-bytes "${MAX_BYTES}" \
    2>&1 | tee "${CSV_OUT}"

echo "[pure_malloc] csv -> ${CSV_OUT}"
