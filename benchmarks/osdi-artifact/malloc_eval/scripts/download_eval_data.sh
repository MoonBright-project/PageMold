#!/usr/bin/env bash
# Fetch evaluation data for the cudaMalloc replay figure.
#
# Modes:
#   traces           Download only the pre-collected trace tarball (66 MiB).
#                    Sufficient to reproduce the paper figure via
#                    malloc_replay.
#   traces+sources   Also fetch HeCBench + CUDA-Samples + Rodinia source
#                    trees (~22 GiB on disk after extraction). Required
#                    only if you want to re-collect traces from scratch.
#
# Usage:
#   download_eval_data.sh <mode> <output_dir>
#
# Examples:
#   download_eval_data.sh traces /scratch/pagemold-eval
#   download_eval_data.sh traces+sources /scratch/pagemold-eval

set -euo pipefail

# -----------------------------------------------------------------------------
# Edit these URLs / checksums for your final artifact release.
# The traces tarball URL is a placeholder until the artifact is uploaded to
# Zenodo (or equivalent permanent hosting).
# -----------------------------------------------------------------------------
TRACES_URL="${PAGEMOLD_TRACES_URL:-https://example.invalid/pagemold-osdi-malloc-traces.tar.gz}"
TRACES_SHA256="${PAGEMOLD_TRACES_SHA256:-TBD-fill-in-after-upload}"

RODINIA_DATA_URL="https://www.dropbox.com/s/cc6cozpboht3mtu/rodinia-3.1-data.tar.gz?dl=1"
RODINIA_DATA_MD5="0cf70bc7bd538794f626c0e04a6447ae"
RODINIA_SRC_GIT="https://github.com/yuhc/gpu-rodinia.git"
HECBENCH_GIT="https://github.com/zjin-lcf/HeCBench.git"
CUDA_SAMPLES_GIT="https://github.com/NVIDIA/cuda-samples.git"

# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------
if [[ $# -lt 2 ]]; then
    echo "usage: $0 <traces|traces+sources> <output_dir>" >&2
    exit 1
fi

MODE="$1"
OUT_DIR="$(readlink -f -- "$2")"

case "${MODE}" in
    traces|traces+sources) ;;
    *) echo "error: unknown mode '${MODE}' (use 'traces' or 'traces+sources')" >&2; exit 1 ;;
esac

mkdir -p "${OUT_DIR}"

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
log() { printf '[download_eval_data] %s\n' "$*"; }

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || { echo "error: '$1' not found on PATH" >&2; exit 1; }
}

verify_sha256() {
    local file="$1" expected="$2"
    if [[ "${expected}" == "TBD-fill-in-after-upload" ]]; then
        log "WARNING: SHA256 placeholder; skipping verify for ${file}"
        return 0
    fi
    local actual
    actual="$(sha256sum -- "${file}" | awk '{print $1}')"
    if [[ "${actual}" != "${expected}" ]]; then
        echo "error: SHA256 mismatch for ${file}" >&2
        echo "       expected: ${expected}" >&2
        echo "       got:      ${actual}" >&2
        exit 1
    fi
    log "SHA256 OK: ${file}"
}

verify_md5() {
    local file="$1" expected="$2"
    local actual
    actual="$(md5sum -- "${file}" | awk '{print $1}')"
    if [[ "${actual}" != "${expected}" ]]; then
        echo "error: MD5 mismatch for ${file}" >&2
        echo "       expected: ${expected}" >&2
        echo "       got:      ${actual}" >&2
        exit 1
    fi
    log "MD5 OK: ${file}"
}

require_cmd curl
require_cmd tar

# -----------------------------------------------------------------------------
# 1. Pre-collected traces (always)
# -----------------------------------------------------------------------------
log "mode=${MODE} out=${OUT_DIR}"

if [[ -d "${OUT_DIR}/malloc_traces" && -f "${OUT_DIR}/malloc_traces/index.csv" ]]; then
    log "malloc_traces already present at ${OUT_DIR}/malloc_traces — skipping download"
else
    TRACES_TGZ="${OUT_DIR}/pagemold-osdi-malloc-traces.tar.gz"
    log "fetching traces tarball (~66 MiB)"
    curl -fL --retry 3 -o "${TRACES_TGZ}" "${TRACES_URL}"
    verify_sha256 "${TRACES_TGZ}" "${TRACES_SHA256}"
    log "extracting traces tarball"
    tar -xzf "${TRACES_TGZ}" -C "${OUT_DIR}"
    rm -f "${TRACES_TGZ}"

    if [[ ! -f "${OUT_DIR}/malloc_traces/index.csv" ]]; then
        echo "error: extracted tarball is missing malloc_traces/index.csv" >&2
        exit 1
    fi
    log "traces ready at ${OUT_DIR}/malloc_traces"
fi

# -----------------------------------------------------------------------------
# 2. Optional: source trees for re-collecting traces from scratch
# -----------------------------------------------------------------------------
if [[ "${MODE}" == "traces+sources" ]]; then
    require_cmd git

    log "mode=traces+sources — pulling source trees (~22 GiB after extraction)"

    # 2a. CUDA Samples
    if [[ -d "${OUT_DIR}/cuda-samples/.git" ]]; then
        log "cuda-samples already cloned"
    else
        log "cloning CUDA Samples"
        git clone --depth 1 "${CUDA_SAMPLES_GIT}" "${OUT_DIR}/cuda-samples"
    fi

    # 2b. HeCBench
    if [[ -d "${OUT_DIR}/HeCBench/.git" ]]; then
        log "HeCBench already cloned"
    else
        log "cloning HeCBench"
        git clone --depth 1 "${HECBENCH_GIT}" "${OUT_DIR}/HeCBench"
    fi

    # 2c. Rodinia source
    if [[ -d "${OUT_DIR}/datasets/rodinia/gpu-rodinia-master" ]]; then
        log "Rodinia source already extracted"
    else
        log "cloning Rodinia source mirror"
        mkdir -p "${OUT_DIR}/datasets/rodinia"
        git clone --depth 1 "${RODINIA_SRC_GIT}" \
                  "${OUT_DIR}/datasets/rodinia/gpu-rodinia-master"
    fi

    # 2d. Rodinia input data (1.1 GiB)
    if [[ -d "${OUT_DIR}/datasets/rodinia/rodinia-data" ]]; then
        log "Rodinia data already extracted"
    else
        RODINIA_TGZ="${OUT_DIR}/datasets/rodinia/rodinia-3.1-data.tar.gz"
        log "fetching Rodinia 3.1 input data (~378 MiB compressed)"
        curl -fL --retry 3 -o "${RODINIA_TGZ}" "${RODINIA_DATA_URL}"
        verify_md5 "${RODINIA_TGZ}" "${RODINIA_DATA_MD5}"
        log "extracting Rodinia data"
        tar -xzf "${RODINIA_TGZ}" -C "${OUT_DIR}/datasets/rodinia"
        rm -f "${RODINIA_TGZ}"
    fi

    # 2e. Symlink HeCBench/src/data → rodinia-data (HeCBench's expected layout)
    if [[ ! -e "${OUT_DIR}/HeCBench/src/data" ]]; then
        ln -sfn "../../datasets/rodinia/rodinia-data" \
                "${OUT_DIR}/HeCBench/src/data"
        log "linked HeCBench/src/data -> datasets/rodinia/rodinia-data"
    fi

    cat <<'EOF'

[download_eval_data] sources ready. Next steps to re-collect traces:

  1. Build CUDA Samples with shared cudart:
        cd <OUT_DIR>/cuda-samples
        # ensure top-level CMakeLists has set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
        cmake -S . -B build && cmake --build build -j

  2. Build HeCBench with --cudart=shared:
        cd <OUT_DIR>/HeCBench/src
        for d in *-cuda; do
            (cd "$d" && make CUDA_ARCH=sm_80 EXTRA_CFLAGS="--cudart=shared -ccbin /usr/bin/g++" -j)
        done

  3. Run collect_traces.py:
        python3 PageMold/benchmarks/osdi-artifact/malloc_eval/scripts/collect_traces.py \
            --intercept-lib PageMold/build/benchmarks/osdi-artifact/malloc_eval/intercept/libcuda_malloc_intercept.so \
            --cuda-samples-dir <OUT_DIR>/cuda-samples \
            --hecbench-dir <OUT_DIR>/HeCBench/src \
            --output-dir <OUT_DIR>/malloc_traces \
            --skip-static --timeout 180

  Wall time: ~6 hours.
EOF
fi

log "done."
