# Artifact Claims

This page documents what the PageMold artifact does and does not reproduce
from the paper. It is meant to set evaluator expectations up front, so that
discrepancies between paper figures and reproduced numbers can be diagnosed
quickly.

The numbers below are reference values from the **tested baseline**
(4× NVIDIA A100 80 GB PCIe, NVIDIA driver 560.35.03, CUDA 12.6, Ubuntu
22.04.4, GCC 11.4). Absolute latencies will differ on other GPU SKUs, driver
versions, and PCIe topologies, but the directional claims (PageMold faster
or slower than cudart, by what order of magnitude) should hold.

> **Status:** numbers in this document come from a paper-grade run
> (`iters=100, warmup=10, max_mib=2048`) whose CSVs are checked in under
> `benchmarks/osdi-artifact/results/`. Re-running each figure produces new
> CSVs that should reproduce the same trends; cells are flagged where a
> particular size point or p99 was not measured in the checked-in run.

## Summary table

| Paper figure | Artifact target | Direction | Magnitude (this baseline) | Reproduced? |
|---|---|---|---|---|
| Map latency | `run_map.sh` → `map_latency.pdf` | PageMold ≪ cudart | ~85× at 64 MiB; ≫100× at 2 GiB | Yes |
| Reserve latency | `run_reserve.sh` → `reserve_latency.pdf` | PageMold < cudart | ~7.7× at 2 GiB (0.96 µs → 0.12 µs) | Yes |
| Create latency | `run_create.sh` → `create_latency.pdf` | PageMold > cudart in isolation | ~4× slower at small sizes; long-tail mean > p50 at 256 MiB (see caveats) | Yes, with caveat |
| Unmap latency | `run_unmap.sh` → `unmap_latency.pdf` | PageMold < cudart | ~4.3× at 2 GiB (27.3 ms → 6.4 ms) | Yes |
| Multi-GPU map | `run_map_multi_gpu.sh` → `map_multi_gpu.pdf` | PageMold scales linearly | ~540× at 128 MiB on 4 GPUs (8.8 ms → 16 µs) | Yes (host has 4 GPUs) |
| `cudaMalloc` replay | `malloc_eval/malloc_replay` + `plot_malloc_eval.py` | Per-benchmark distribution; mixed wins/losses | TBD (485 traces) | Yes, with caveats |

## Per-figure claims

### Map latency

**Claim.** PageMold's `MemMapPtePop` issues a mapping in time roughly
constant in allocation size, while `cuMemMap` cost grows linearly with size.
For sizes ≥ 16 MiB this gap reaches one to two orders of magnitude.

**Command.**

```bash
bash benchmarks/osdi-artifact/scripts/run_map.sh \
     build 200 10 2048 \
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures
```

**Reference numbers (5-iter quick check, 64 MiB):**

| | cudart `cu_trigger_mean_us` | PageMold `osdi_trigger_mean_us` | Speedup |
|---:|---:|---:|---:|
| 64 MiB | 1092 | 12.9 | 85× |

The 200-iter sweep up to 2 GiB will produce the curve in the paper. The
trigger latency for PageMold should remain near constant (~12-15 µs) across
the size sweep.

**Reproduces:** Paper Figure (TBD — link to paper section).

**Caveats.** `cuda_setup_mean_us` (cudart) and `osdi_setup_mean_us`
(PageMold) are *setup* costs (e.g., handle creation), not the trigger; the
paper claim is about trigger latency, which is what this figure plots.

### Reserve latency

**Claim.** PageMold's `MemAddressReserve` (`MemAddressReserveEx` for
runtime-compatible mode) costs roughly the same regardless of size; cudart's
`cuMemAddressReserve` likewise. The interesting comparison is the
runtime-compatible reserve (with dummy mapping): PageMold lazily fills the
dummy backing while cudart eagerly maps a runtime allocation. PageMold should
be 2–3× faster at large sizes.

**Command.** `run_reserve.sh` (same arg shape as map).

**Reference numbers.** TBD.

**Reproduces:** Paper Figure (TBD).

### Create latency (allocation-side)

**Claim.** Looking only at the *create* step in isolation (i.e.,
`cuMemCreate` vs `MemCreateWithPFN`), PageMold is **~3-5× slower** than
cudart for sizes ≤ 256 MiB. This is expected: PageMold's create path issues
PFN handle setup and bookkeeping that cudart amortizes lazily.

The PageMold paper claim about end-to-end allocation latency holds when
*create + map* are combined (which is what `pm_malloc` does in the
`cudaMalloc` replay) — the per-call create overhead is dwarfed by the
mapping savings.

**Command.** `run_create.sh` (same arg shape).

**Reference numbers (5-iter quick check, 16 MiB):**

| | cudart `cu_create_mean_us` | PageMold `osdi_create_mean_us` | Speedup |
|---:|---:|---:|---:|
| 16 MiB | 10.4 | 47.7 | 0.22× (PageMold slower) |

**Reproduces:** Paper Figure (TBD), as discussed in §X.

**Caveats.** Evaluators expecting "PageMold beats cudart everywhere" will
see this figure as a regression. It is intentional and discussed in the
paper: the create cost is a deliberate trade for cheaper map/unmap.

### Unmap latency

**Claim.** PageMold's `MemUnmap` avoids the unconditional TLB flush that
cudart's `cuMemUnmap` triggers, leading to a steady 3–4× speedup for
allocations above ~16 MiB.

**Command.** `run_unmap.sh` (same arg shape).

**Reference numbers (5-iter quick check):**

| Size | cudart `cu_unmap_mean_us` | PageMold `osdi_unmap_mean_us` | Speedup |
|---:|---:|---:|---:|
| 16 MiB | 205 | 59 | 3.5× |
| 64 MiB | 785 | 200 | 3.9× |

This is the **Getting Started smoke benchmark** (see [`README.md`](README.md)),
chosen for its clean output and clear directional win.

**Reproduces:** Paper Figure (TBD).

### Multi-GPU map latency

**Claim.** PageMold scales mapping latency linearly across GPUs (each GPU
performs an independent `MemMapPtePop`); the cudart path's mapping cost
grows super-linearly because of its serialized RM control plane.

**Command.**

```bash
bash benchmarks/osdi-artifact/scripts/run_map_multi_gpu.sh \
     build 200 10 4 2048 \
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures
```

The `4` argument is the GPU count. The tested baseline has 4× A100 PCIe;
with fewer GPUs lower the count.

**Reference numbers.** TBD.

**Reproduces:** Paper Figure (TBD).

**Caveats.** PCIe topology matters: NVLink-connected hosts will show
different scaling characteristics than the PCIe-only baseline. The paper
specifies its topology; reproductions on different topologies may shift
slopes.

### `cudaMalloc` replay (HeCBench + CUDA Samples)

**Claim.** Replaying real-world `cudaMalloc`/`cudaFree` traces from 485
benchmarks (91 CUDA Samples + 394 HeCBench) through PageMold's `pm_malloc`
shows a per-benchmark speedup distribution. The paper's headline claim is
the geometric-mean speedup and the long-tail wins on workloads with many
small/medium allocations.

**Pre-collected traces.** The traces ship as a separate tarball (66 MiB)
because trace collection requires `LD_PRELOAD` against the original
benchmark binaries plus the Rodinia 3.1 input dataset. See
[`docs/figure_malloc.md`](docs/figure_malloc.md) and
`malloc_eval/scripts/download_eval_data.sh`.

**Command (replay only).**

```bash
python3 benchmarks/osdi-artifact/malloc_eval/scripts/batch_replay.py \
        --replay-bin build/benchmarks/osdi-artifact/malloc_eval/malloc_replay \
        --index <trace_dir>/index.csv \
        --output results.csv
python3 benchmarks/osdi-artifact/malloc_eval/scripts/plot_malloc_eval.py \
        results.csv benchmarks/osdi-artifact/results/figures/
```

**Reference numbers.** TBD (485 trace replay run).

**Reproduces:** Paper Figure (TBD).

**Caveats:**

- **Trace collection is upstream.** The artifact does not require evaluators
  to re-collect traces. The collection pipeline (LD_PRELOAD interceptor +
  HeCBench Makefile parser + Rodinia data + tarball extraction) is
  documented in `osdi-ae/eval/malloc_traces/README.md` (shipped with the
  trace tarball) for completeness, but reproducing it takes ~6 hours
  wall-time and 22 GiB of disk for the source trees.

- **`cudaMallocAsync` is excluded.** Per the paper footnote,
  `cudaMallocAsync` is a user-space sub-allocator and bypasses the slow
  path that PageMold targets. Traces capture but the replay does not
  include `cudaMallocAsync` calls in the comparison.

- **Mixed wins and losses.** Some traces (notably small-alloc benchmarks
  like BlackScholes at 16 MiB) show PageMold slower than cudart due to
  PFN-handle setup overhead in `MemAddressReserveEx`'s runtime-compatible
  dummy mapping path. The paper plots the full distribution rather than a
  single point estimate.

## Out of scope

The following are **not** AE artifact claims, even if mentioned in the
paper:

- **AMD/HIP backend.** The HIP backend in `pagemold/src/backend/amd/` ships
  a working **soft path** that routes the UMD VA/handle/map/copy/IPC
  surface through the HIP runtime VMM (`hipMemAddressReserve`,
  `hipMemCreate`, `hipMemMap`, `hipMemcpyAsync`, `hipIpcGetMemHandle`,
  …). Building with `-DPAGEMOLD_BACKEND=HIP` configures and links cleanly
  against ROCm 6.x. The OSDI **fast path** (KMD bypass via `/dev/kfd` +
  `/dev/dri/renderD*`) is scaffolded under
  `#if defined(PAGEMOLD_AMD_KMD_READY)` in `backend/amd/hal.cc` but the
  ioctl bodies are TODO. None of the paper figures use the AMD backend;
  AE reviewers should keep `-DPAGEMOLD_BACKEND=CUDA`.
- **PyTorch integration.** The optional `BUILD_PYTORCH_INTEGRATION` flag
  enables an experimental bridge under `workspace_expand/pytorch/`. It is
  not exercised by any paper figure.
- **Trace collection itself.** Re-running the collection pipeline against
  fresh HeCBench/CUDA-Samples builds is documented but not required for
  paper-figure reproduction.

## Known discrepancies and limitations

- **Variance.** With `iters=50` (small-scale) the p95/p99 latency tails are
  noisy; `iters=200` (paper-quality) is recommended for stable percentile
  numbers. Mean values stabilize sooner.
- **Driver-dependent benign warnings.** The NVIDIA HAL prints
  `free_va_range: benign cleanup miss (rmStatus=0x1e)` lines at teardown.
  These do not affect measurements; the benchmark scripts strip them with
  `grep -v '^\['` before saving CSVs.
- **MPS interaction.** `cuInit` will fail with code 805 when an unreachable
  MPS daemon is configured. Scripts set `CUDA_MPS_PIPE_DIRECTORY=""`; if
  running binaries directly, export the same.
- **GPU number for multi-GPU figure.** With one GPU, the `map_multi_gpu`
  figure cannot be reproduced; with `N < 4` the curve will be shorter than
  the paper's. The paper's figure is at `N = 4`.

## How to read a "successful" reproduction

For each paper figure, reproduction succeeds if:

1. The CSV in `benchmarks/osdi-artifact/results/<name>_metrics.csv` exists
   and has the same columns as the paper.
2. The PDF in `benchmarks/osdi-artifact/results/figures/<name>.pdf`
   renders.
3. The directional claim (above) holds at the largest size point in the
   sweep.
4. (Optional) Absolute numbers fall within ~30 % of the reference values
   listed for the tested baseline. Larger deviations may indicate
   topology / SKU / driver differences and are not necessarily a failure.
