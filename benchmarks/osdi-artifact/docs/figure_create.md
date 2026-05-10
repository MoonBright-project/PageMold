# Figure: Create latency

Reproduces the **allocation-create latency** figure: the cost of allocating
physical backing for a region (no mapping yet). PageMold's
`MemCreateWithPFN` is **slower** in isolation than `cuMemCreate` because it
does eager PFN handle setup and host-side bookkeeping; the paper documents
this as a deliberate trade for cheaper subsequent map/unmap.

## Command

```bash
bash benchmarks/osdi-artifact/scripts/run_create.sh \
     build 200 10 256 \
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures
```

Arguments: `<build_dir> <iters> <warmup> <max_mib> <out_root> <fig_root>`.

Note `max_mib=256` (smaller than other figures) — `MemCreateWithPFN`'s host
PFN buffer scales with allocation size, and going past ~512 MiB causes a
mean blow-up due to long-tail allocations (see Caveats).

Wall time: ~10 min on the tested baseline.

## Outputs

- `results/create_metrics.csv`
- `results/figures/create_latency.pdf`

## CSV columns

```
size_mib,
cuda_create_mean_us,cuda_create_p50_us,cuda_create_p95_us,
osdi_create_mean_us,osdi_create_p50_us,osdi_create_p95_us
```

## Reference numbers (tested baseline, `iters=100 warmup=10 max=256`)

| size_mib | cuda_create_mean_us | osdi_create_mean_us | osdi_create_p50_us | osdi_create_p95_us |
|---:|---:|---:|---:|---:|
| 64 | 12.7 | 50.2 | 50.0 | 52.3 |
| 128 | 15.3 | 54.0 | 53.6 | 57.4 |
| 256 | 19.8 | 6512 (long-tail) | 152.8 | 15743 |

PageMold is **3–4× slower** than cudart for sizes ≤ 128 MiB on the median.
At 256 MiB the **mean** is heavily skewed by long-tail outliers from PFN
buffer allocation; the **p50 (153 µs)** is the right number to compare to
cudart's 19.8 µs.

## How to interpret

- **Headline columns:** the paper plots `cuda_create_mean_us` vs
  `osdi_create_mean_us`. Be aware that at 256 MiB the PageMold mean is
  dominated by tail outliers — `osdi_create_p50_us` is the more
  representative central tendency.
- **Why is PageMold slower here?** `MemCreateWithPFN` allocates a host
  PFN buffer of `size / page_size` qwords. For a 256 MiB allocation at
  2 MiB pages, that is 1024 qwords (small), but a few iterations hit
  page-cache misses or libc allocator slow paths that show up as extreme
  tail latency. Cudart's `cuMemCreate` defers most of this work to the
  subsequent `cuMemMap`.
- **The paper's full claim** is about end-to-end `cudaMalloc` semantics:
  `pm_malloc` (create + map combined) beats `cudaMalloc` because the
  cheaper map step dominates. That comparison is in
  [`figure_malloc.md`](figure_malloc.md), not here.

## Caveats

- **Do not interpret this figure in isolation as a regression** — the paper
  explicitly discusses the create-vs-map trade-off, and CLAIMS.md flags it.
- **Long-tail mean at 256 MiB.** This is reproducible run-to-run with the
  current `MemCreateWithPFN` implementation. A future revision may move the
  PFN buffer to a pre-allocated arena to flatten the tail.

## Common issues

- **Build error: `create_latency.cu:...: error: ...`** — usually missing
  CUDA Toolkit headers. Re-check `INSTALL.md`.
- **Mean blows up far above 6500 µs.** Run is interleaved with another GPU
  workload that is fragmenting host memory; rerun on an idle host.
