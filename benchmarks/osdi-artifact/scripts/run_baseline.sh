#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
REPEAT_RUNS="${2:-5}"
MAX_PAGES="${3:-32}"
ITERS="${4:-200}"
WARMUP="${5:-20}"
MAX_MIB="${6:-2048}"
MAX_CREATE_MIB="${7:-256}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="benchmarks/osdi-artifact/results/baseline_${TS}"
mkdir -p "${OUT_ROOT}"

run_step() {
  local name="$1"
  shift
  echo "==== ${name} ===="
  "$@" | tee "${OUT_ROOT}/${name}.log"
}

echo "== OSDI baseline suite =="
echo "build_dir=${BUILD_DIR}"
echo "repeat_runs=${REPEAT_RUNS} max_pages=${MAX_PAGES}"
echo "bench iters=${ITERS} warmup=${WARMUP} max_mib=${MAX_MIB} max_create_mib=${MAX_CREATE_MIB}"
echo "out_root=${OUT_ROOT}"

run_step test_async_smoke \
  ctest --test-dir "${BUILD_DIR}" --output-on-failure -R "^test_nv_osdi_async_cross_stream_mixed_smoke$"

run_step test_async_medium \
  ctest --test-dir "${BUILD_DIR}" --output-on-failure -R "^test_nv_osdi_async_cross_stream_mixed_medium$"

run_step test_async_stress \
  ctest --test-dir "${BUILD_DIR}" --output-on-failure -R "^test_nv_osdi_async_cross_stream_mixed_stress$"

run_step test_map_multi \
  env PAGEMOLD_TEST_MAX_PAGES="${MAX_PAGES}" \
  ctest --test-dir "${BUILD_DIR}" --output-on-failure -R "^test_nv_osdi_umd_map_multi_2mb$"

run_step test_repeat_gate \
  tests/umd/nvidia/scripts/run_repeat_map_multi_2mb.sh "${BUILD_DIR}" "${REPEAT_RUNS}" "${MAX_PAGES}"

BIN_MICRO="${BUILD_DIR}/benchmarks/osdi-artifact/micro"
run_step bench_reserve "${BIN_MICRO}/reserve_latency" "${ITERS}" "${WARMUP}" "${MAX_MIB}"
run_step bench_create "${BIN_MICRO}/create_latency" "${ITERS}" "${WARMUP}" "${MAX_CREATE_MIB}"
run_step bench_map "${BIN_MICRO}/map_latency" "${ITERS}" "${WARMUP}" "${MAX_MIB}" range
run_step bench_unmap "${BIN_MICRO}/unmap_latency" "${ITERS}" "${WARMUP}" "${MAX_MIB}"

echo "[PASS] baseline suite completed"
echo "logs: ${OUT_ROOT}"
