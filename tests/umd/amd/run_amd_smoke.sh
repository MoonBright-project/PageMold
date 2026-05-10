#!/usr/bin/env bash
# Run AMD UMD smoke tests sequentially with pass/fail/skip reporting.
# Usage: ./run_amd_smoke.sh [build_dir]
#   build_dir: path to cmake build directory (default: build)

set -uo pipefail

BUILD_DIR="${1:-build}"

TESTS=(
  "test_amd_umd_page_geometry"
  "test_amd_umd_error_handling"
  "test_amd_umd_address_reserve"
  "test_amd_umd_mem_create_pfn"
  "test_amd_umd_mem_create_contig"
  "test_amd_umd_export_user_pgt"
  "test_amd_umd_map_2mb_fast"
  "test_amd_umd_map_multi_2mb"
  "test_amd_umd_memcopy_raw"
  "test_amd_umd_map_async"
  "test_amd_umd_map_contig_raw"
  "test_amd_umd_tlb_flush"
)

echo "== AMD UMD smoke tests: build_dir=${BUILD_DIR} =="
echo ""
echo "Default smoke policy:"
echo "  - raw map path expects leaf_level=2 / 2MB-slot"
echo "  - map_multi_2mb covers validated pages=2/4 only by default"
echo "  - pages=8 remains a manual diagnostic probe"
echo ""

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0

for t in "${TESTS[@]}"; do
  printf "%-50s " "${t}"

  # Try running via ctest first
  TEST_BIN="${BUILD_DIR}/tests/umd/amd/${t}"
  if [[ -x "${TEST_BIN}" ]]; then
    output=$("${TEST_BIN}" 2>&1)
    rc=$?
  else
    # Fallback to ctest
    output=$(ctest --test-dir "${BUILD_DIR}" -R "^${t}$" --output-on-failure 2>&1)
    rc=$?
  fi

  if [[ ${rc} -eq 0 ]]; then
    echo "[PASS]"
    PASS_COUNT=$((PASS_COUNT + 1))
  elif [[ ${rc} -eq 77 ]]; then
    echo "[SKIP]"
    SKIP_COUNT=$((SKIP_COUNT + 1))
  else
    echo "[FAIL]"
    echo "  Output: ${output}"
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
done

echo ""
echo "== AMD UMD smoke test summary =="
echo "  PASS: ${PASS_COUNT}"
echo "  SKIP: ${SKIP_COUNT}"
echo "  FAIL: ${FAIL_COUNT}"
echo "  TOTAL: ${#TESTS[@]}"

if [[ ${FAIL_COUNT} -gt 0 ]]; then
  echo ""
  echo "[FAIL] Some tests failed"
  exit 1
elif [[ ${PASS_COUNT} -eq 0 && ${SKIP_COUNT} -gt 0 ]]; then
  echo ""
  echo "[SKIP] All tests skipped (HIP not available?)"
  exit 77
else
  echo ""
  echo "[PASS] AMD UMD smoke completed"
  exit 0
fi
