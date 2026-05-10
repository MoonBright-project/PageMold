#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EVAL_DIR="${SCRIPT_DIR}/.."

BUILD_DIR="${1:?Usage: $0 <build_dir> [cuda_samples_dir] [hecbench_src_dir] [output_dir]}"
CUDA_SAMPLES_DIR="${2:-}"
HECBENCH_SRC_DIR="${3:-}"
OUTPUT_DIR="${4:-${EVAL_DIR}/output}"

INTERCEPT_LIB="${BUILD_DIR}/benchmarks/osdi-artifact/malloc_eval/libcuda_malloc_intercept.so"
REPLAY_BIN="${BUILD_DIR}/benchmarks/osdi-artifact/malloc_eval/malloc_replay"

TRACES_DIR="${OUTPUT_DIR}/traces"
RESULTS_DIR="${OUTPUT_DIR}/results"
FIGURES_DIR="${OUTPUT_DIR}/figures"

mkdir -p "${TRACES_DIR}" "${RESULTS_DIR}" "${FIGURES_DIR}"

# --- Step 1: Collect traces ---
echo "=== Step 1: Collecting malloc traces ==="
COLLECT_ARGS="--intercept-lib ${INTERCEPT_LIB} --output-dir ${TRACES_DIR}"
if [ -n "${CUDA_SAMPLES_DIR}" ]; then
    COLLECT_ARGS="${COLLECT_ARGS} --cuda-samples-dir ${CUDA_SAMPLES_DIR}"
fi
if [ -n "${HECBENCH_SRC_DIR}" ]; then
    COLLECT_ARGS="${COLLECT_ARGS} --hecbench-dir ${HECBENCH_SRC_DIR}"
fi
python3 "${SCRIPT_DIR}/collect_traces.py" ${COLLECT_ARGS}

# --- Step 2: Replay through cudaMalloc vs PageMold ---
echo ""
echo "=== Step 2: Replaying traces ==="
INDEX_FILE="${TRACES_DIR}/index.csv"
if [ ! -f "${INDEX_FILE}" ]; then
    echo "No index.csv found at ${INDEX_FILE}"
    exit 1
fi

TOTAL=$(tail -n +2 "${INDEX_FILE}" | wc -l)
COUNT=0
tail -n +2 "${INDEX_FILE}" | while IFS=, read -r suite benchmark num_allocs total_bytes trace_file; do
    COUNT=$((COUNT + 1))
    RESULT_DIR="${RESULTS_DIR}/${suite}"
    mkdir -p "${RESULT_DIR}"
    RESULT_CSV="${RESULT_DIR}/${benchmark}.csv"

    echo "[${COUNT}/${TOTAL}] Replaying ${suite}/${benchmark} (${num_allocs} allocs)..."
    PAGEMOLD_ALLOW_LARGE_PFN_HANDLE=1 "${REPLAY_BIN}" "${trace_file}" 2 \
        --csv-out="${RESULT_CSV}" 2>&1 | grep -E "^(Speedup|  \[)" || true
done

# --- Step 3: Plot ---
echo ""
echo "=== Step 3: Generating figures ==="
python3 "${SCRIPT_DIR}/plot_malloc_eval.py" \
    --results-dir "${RESULTS_DIR}" \
    --output "${FIGURES_DIR}/malloc_eval_speedup.pdf"

echo ""
echo "=== Done ==="
echo "Traces:  ${TRACES_DIR}"
echo "Results: ${RESULTS_DIR}"
echo "Figures: ${FIGURES_DIR}"
