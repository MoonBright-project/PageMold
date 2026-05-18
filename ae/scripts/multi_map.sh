#!/usr/bin/env bash
#
# OSDI'26 AE — Claim C1 (cont.): multi-GPU mapping cost on 1/2/4 GPUs.
#
# Thin entry point referenced by OSDI-26-AE/README.md. Forwards to
# benchmarks/osdi-artifact/scripts/run_map_multi_gpu.sh.
#
# Usage:
#   bash ae/scripts/multi_map.sh [build_dir] [iters] [warmup] [gpus] \
#                                [max_mib] [out_root] [fig_root]

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
IMPL="${REPO_ROOT}/benchmarks/osdi-artifact/scripts/run_map_multi_gpu.sh"

BUILD_DIR="${1:-build}"
ITERS="${2:-100}"
WARMUP="${3:-10}"
GPUS="${4:-4}"
MAX_MIB="${5:-2048}"
OUT_ROOT="${6:-benchmarks/osdi-artifact/results}"
FIG_ROOT="${7:-benchmarks/osdi-artifact/results/figures}"

exec "${IMPL}" "${BUILD_DIR}" "${ITERS}" "${WARMUP}" "${GPUS}" "${MAX_MIB}" "${OUT_ROOT}" "${FIG_ROOT}"
