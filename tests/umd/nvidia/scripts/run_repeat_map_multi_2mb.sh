#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
RUNS="${2:-5}"
MAX_PAGES="${3:-32}"
TEST_NAME="test_nv_osdi_umd_map_multi_2mb"

for ((i=1; i<=RUNS; ++i)); do
  echo "==== [${i}/${RUNS}] ${TEST_NAME} ===="
  if ! PAGEMOLD_TEST_MAX_PAGES="${MAX_PAGES}" \
      ctest --test-dir "${BUILD_DIR}" -V -R "^${TEST_NAME}$"; then
    echo "[FAIL] ${TEST_NAME} failed at iteration ${i}" >&2
    exit 1
  fi
done

echo "[PASS] ${TEST_NAME} passed ${RUNS} consecutive runs (max_pages=${MAX_PAGES})"
