# Figure: Reserve latency

Reproduces the **VA-reservation latency** figure: the cost of reserving
(but not yet mapping) a contiguous virtual address range. PageMold's
`MemAddressReserve` carves from a pre-allocated bootstrap arena, while
`cuMemAddressReserve` makes a per-call RM ioctl.

## Command

```bash
bash benchmarks/osdi-artifact/scripts/run_reserve.sh \
     build 200 10 2048 \
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures
```

Arguments: `<build_dir> <iters> <warmup> <max_mib> <out_root> <fig_root>`.

Wall time: ~5–10 min on the tested baseline.

## Outputs

- `results/reserve_metrics.csv`
- `results/figures/reserve_latency.pdf`

## CSV columns

```
size_mib,
cuda_reserve_mean_us,cuda_reserve_p50_us,cuda_reserve_p95_us,
osdi_reserve_mean_us,osdi_reserve_p50_us,osdi_reserve_p95_us
```

## Reference numbers (tested baseline, `iters=100 warmup=10`)

| size_mib | cuda_reserve_mean_us | osdi_reserve_mean_us | speedup |
|---:|---:|---:|---:|
| 512 | 0.951 | 0.125 | 7.6× |
| 1024 | 0.950 | 0.124 | 7.7× |
| 2048 | 0.957 | 0.124 | 7.7× |

Both paths are size-independent because they only touch VA metadata, not
physical pages — but PageMold avoids the per-call RM round-trip, so the
absolute latency is ~8× lower across all sizes.

## How to interpret

- **Headline column:** `osdi_reserve_mean_us` vs `cuda_reserve_mean_us`.
  The two are flat lines at very different y-values; the paper figure makes
  the bar-chart gap clear.
- The **runtime-compatible reserve** (with dummy mapping) is *not* what
  this figure measures. That path is exercised by the `cudaMalloc` replay
  (see [`figure_malloc.md`](figure_malloc.md)) where it is part of
  end-to-end allocation.

## Common issues

- **Numbers in the sub-microsecond range have noisy p95.** The benchmark
  captures wall-clock time around a single ioctl/syscall pair. With
  `iters=200` the mean is stable; p95 still fluctuates by tens of
  nanoseconds run-to-run. Means are the headline.
