# Figure: cudaMalloc replay

Reproduces the **`cudaMalloc` replay** evaluation: replaying real-world
allocation/free sequences from 485 benchmarks (91 CUDA Samples + 394
HeCBench) through both `cudaMalloc`/`cudaFree` and PageMold's
`pm_malloc`/`pm_free`, then plotting the per-benchmark speedup distribution.

## Trace dataset

The 485 traces were collected by running each benchmark under an
`LD_PRELOAD` interceptor (`libcuda_malloc_intercept.so`) that captures 14
CUDA memory APIs. The collection process is documented separately; see the
README inside the trace tarball:

- Master index: `index.csv` (538 rows: 485 OK + 53 NO_ALLOCS)
- `cuda-samples/<name>.csv` — 91 traces from CUDA Samples
- `hecbench/<name>.csv` — 394 traces from HeCBench

Each trace is a CSV with `# `-prefixed metadata header
(`benchmark`, `binary_path`, `cuda_runtime`, `captured_at`, `exit_code`, …)
followed by `seq,api,size_bytes,ptr,arg0,arg1,latency_ns` rows.

## Step 1. Fetch the traces

```bash
bash benchmarks/osdi-artifact/malloc_eval/scripts/download_eval_data.sh \
     traces \
     /path/to/eval/data
```

This pulls a 66 MiB tarball and extracts to
`/path/to/eval/data/malloc_traces/`. (Optional: pass `traces+sources` to
also fetch the HeCBench / CUDA-Samples / Rodinia source trees, ~22 GiB,
needed only if you want to re-collect traces from scratch.)

## Step 2. Build the replay binary

The replay binary is built as part of the standard
`-DBUILD_BENCHMARKS=ON` build:

```
build/benchmarks/osdi-artifact/malloc_eval/malloc_replay
```

If it is not present, see [`../INSTALL.md`](../INSTALL.md) step 3.

## Step 3. Replay a single trace (sanity check)

```bash
CUDA_MPS_PIPE_DIRECTORY="" PAGEMOLD_ALLOW_LARGE_PFN_HANDLE=1 \
  build/benchmarks/osdi-artifact/malloc_eval/malloc_replay \
  /path/to/eval/data/malloc_traces/cuda-samples/BlackScholes.csv 2
```

Expected output (numbers vary):

```
Trace: .../BlackScholes.csv (10 entries, 5 allocs, warmup=2)

--- cudaMalloc ---
  [cudaMalloc] allocs=5 frees=5 total_bytes=80000000
  [cudaMalloc] alloc: total=2012us avg=402us p50=70us p95=1058us
  [cudaMalloc] free:  total=...

--- PageMold (pm_malloc) ---
  [pm_malloc] allocs=5 frees=5 total_bytes=80000000
  [pm_malloc] alloc: total=15085us avg=3017us p50=2996us p95=3138us

Speedup: 0.133x (cudaMalloc/pm_malloc alloc time)
```

(The 0.13× on BlackScholes is expected for a small-alloc benchmark; the
paper's headline is the geometric-mean speedup across all 485 traces, where
small-alloc losses are dominated by large-alloc wins.)

## Step 4. Batch replay across all 485 traces

> **Status:** the batch driver script (`batch_replay.py`) is the next
> item on the malloc-eval task list and is not yet checked in. The
> minimal one-liner below reproduces the same data:

```bash
mkdir -p results
echo "trace,num_allocs,total_bytes,cuda_total_us,pm_total_us,speedup" > results/malloc_eval.csv
while IFS= read -r trace; do
  out=$(CUDA_MPS_PIPE_DIRECTORY="" PAGEMOLD_ALLOW_LARGE_PFN_HANDLE=1 \
        build/benchmarks/osdi-artifact/malloc_eval/malloc_replay "$trace" 2 \
        --csv-out=/tmp/single.csv 2>/dev/null && tail -1 /tmp/single.csv)
  echo "$out" >> results/malloc_eval.csv
done < <(awk -F, 'NR>1 && $6+0 > 0 {print $5}' /path/to/eval/data/malloc_traces/index.csv)
```

(`$5` is `trace_file`, `$6` is `num_allocs` — only traces with
`num_allocs > 0` are replayed.)

Wall time: depends on trace lengths; ~30–60 min for the full 485 set on
the tested baseline.

## Step 5. Plot the distribution

```bash
python3 benchmarks/osdi-artifact/malloc_eval/scripts/plot_malloc_eval.py \
        results/malloc_eval.csv \
        benchmarks/osdi-artifact/results/figures/
```

Produces `malloc_eval_distribution.pdf` (CDF / box plot of per-benchmark
speedup) under `results/figures/`.

## Reference numbers

> TBD — checked-in CSV from a full 485-trace replay run is pending.

The paper claim is the geometric-mean speedup across 485 traces and the
shape of the distribution (long-tail wins on benchmarks with many
medium/large allocations; modest losses on small-only-alloc benchmarks).

## How to interpret

- **Per-trace speedup** = `cuda_total_us / pm_total_us`. Above 1 means
  PageMold wins on that benchmark.
- **The figure plots a distribution**, not a single mean. Tail wins are
  more important than the median — the paper specifically highlights
  workloads where PageMold turns ~ms-scale `cudaMalloc` calls into ~µs
  `pm_malloc` calls.
- **`cudaMallocAsync` exclusion.** Per the paper footnote,
  `cudaMallocAsync` is a user-space sub-allocator that bypasses the slow
  path PageMold targets. The interceptor logs it, but the replay does
  *not* compare it (only `cudaMalloc` / `cuMemAlloc_v2` / their `*Free`
  partners are replayed).

## Caveats

- **Small-alloc benchmarks show PageMold slower.** BlackScholes (5 allocs
  of ~16 MiB each) hits PageMold's `MemAddressReserveEx` runtime-compatible
  dummy-mapping overhead and runs at ~0.13×. This is in the long tail of
  the distribution.
- **Some traces hit GPU memory limits.** A few HeCBench traces allocate
  >40 GiB cumulatively. The replay reuses memory after each `cudaFree`,
  so peak GPU use stays bounded; if you see OOM during a specific trace,
  filter it out via `index.csv`.
- **Trace replay is single-threaded by design.** The interceptor preserves
  total order across threads via a global `seq` counter; the replay walks
  that order linearly. Multi-stream concurrency seen at collection time
  is *not* preserved (which is fine for measuring the slow-path cost).

## Re-collecting traces from scratch (optional)

Not required for paper-figure reproduction. If you want to re-run the
collection pipeline (e.g., on a different driver version):

1. Fetch the optional source trees:
   `bash malloc_eval/scripts/download_eval_data.sh traces+sources /path`
2. Build CUDA Samples + HeCBench with **shared cudart**:
   - CUDA Samples: `set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)` in
     their top-level CMakeLists.
   - HeCBench: `make EXTRA_CFLAGS="--cudart=shared -ccbin /usr/bin/g++"`.
3. Run:
   ```bash
   python3 malloc_eval/scripts/collect_traces.py \
     --intercept-lib build/.../libcuda_malloc_intercept.so \
     --cuda-samples-dir /path/cuda-samples \
     --hecbench-dir /path/HeCBench/src \
     --output-dir /path/malloc_traces
   ```

Wall time: ~6 hours, ~22 GiB disk for the source trees. Output is
`/path/malloc_traces/index.csv` plus the per-benchmark CSVs.

## Common issues

- **`cuInit failed: 805`** — set `CUDA_MPS_PIPE_DIRECTORY=""` (the replay
  binary does this internally if launched via `download_eval_data.sh`,
  but you must export it when running ad-hoc).
- **`pm_malloc(...) failed: ...`** — out of GPU memory or the trace
  contains an allocation larger than the allowed PFN handle size. Set
  `PAGEMOLD_ALLOW_LARGE_PFN_HANDLE=1`.
- **Trace file looks corrupted** — the metadata header is `# `-prefixed;
  if your editor stripped those lines, redownload the tarball.
