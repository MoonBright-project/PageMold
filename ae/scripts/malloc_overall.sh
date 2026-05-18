#!/usr/bin/env bash
# OSDI'26 AE — Claim C2: malloc-overall sweep across CUDA Samples / HeCBench.
# Thin wrapper around benchmarks/osdi-artifact/malloc_eval/scripts/run_all.sh.
#
# Usage:
#   bash ae/scripts/malloc_overall.sh <build_dir> [cuda_samples_dir] \
#                                     [hecbench_src_dir] [output_dir]
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${REPO_ROOT}/benchmarks/osdi-artifact/malloc_eval/scripts/run_all.sh" "$@"
