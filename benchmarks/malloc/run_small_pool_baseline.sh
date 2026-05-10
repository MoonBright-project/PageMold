#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"/../../.. && pwd)"
BIN="$ROOT_DIR/build/benchmarks/osdi/malloc/osdi_async_small_pool_latency"

GPU="${CUDA_VISIBLE_DEVICES:-1}"
ITERS="${ITERS:-1000}"
WARMUP="${WARMUP:-100}"
STREAMS="${STREAMS:-1}"
MIN_BYTES="${MIN_BYTES:-512}"
MAX_BYTES="${MAX_BYTES:-2097152}"
MODE="${MODE:-both}"

if [[ ! -x "$BIN" ]]; then
  echo "benchmark binary not found: $BIN" >&2
  echo "build it first: cmake --build $ROOT_DIR/build --target osdi_async_small_pool_latency -j4" >&2
  exit 1
fi

echo "# small-pool baseline"
echo "# gpu=$GPU mode=$MODE iters=$ITERS warmup=$WARMUP streams=$STREAMS min_bytes=$MIN_BYTES max_bytes=$MAX_BYTES"

CUDA_VISIBLE_DEVICES="$GPU" \
"$BIN" \
  --mode "$MODE" \
  --iters "$ITERS" \
  --warmup "$WARMUP" \
  --streams "$STREAMS" \
  --min-bytes "$MIN_BYTES" \
  --max-bytes "$MAX_BYTES"
