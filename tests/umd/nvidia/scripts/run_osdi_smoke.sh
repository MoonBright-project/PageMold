#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
REPEAT_RUNS="${2:-5}"
MAX_PAGES="${3:-32}"
INCLUDE_DIAG="${4:-0}"

TESTS=(
  "test_nv_osdi_umd_map_async"
  "test_nv_osdi_umd_unmap_async"
  "test_nv_osdi_async_allocator"
  "test_nv_osdi_async_cross_stream_mixed_smoke"
  "test_nv_osdi_umd_export_user_pgt"
  "test_nv_osdi_umd_export_user_pgt_alignment"
  "test_nv_osdi_wrapper_cumem_map_setaccess"
  "test_nv_osdi_wrapper_cumem_map_setaccess_multi"
  "test_nv_osdi_wrapper_cumem_unmap_not_mapped"
)

if [[ "${INCLUDE_DIAG}" == "1" ]]; then
  TESTS+=(
    "test_nv_osdi_umd_export_user_pgt_no_nvassert"
    "test_nv_osdi_no_nvassert_log"
  )
fi

echo "== OSDI smoke: build_dir=${BUILD_DIR} repeat_runs=${REPEAT_RUNS} max_pages=${MAX_PAGES} include_diag=${INCLUDE_DIAG}"

for t in "${TESTS[@]}"; do
  echo "==== ${t} ===="
  PAGEMOLD_TEST_MAX_PAGES="${MAX_PAGES}" \
    ctest --test-dir "${BUILD_DIR}" -V -R "^${t}$"
done

echo "==== repeat stability gate ===="
tests/umd/nvidia/scripts/run_repeat_map_multi_2mb.sh "${BUILD_DIR}" "${REPEAT_RUNS}" "${MAX_PAGES}"

echo "[PASS] OSDI smoke completed"
