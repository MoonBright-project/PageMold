# Figure: Unmap latency

Reproduces the **unmap-latency** figure: the cost of unmapping a previously
mapped allocation. PageMold's `MemUnmap` skips the unconditional TLB flush
that `cuMemUnmap` issues on every call, yielding a steady 3–4× speedup
across the size sweep.

This is the **Getting Started smoke benchmark** (see [`../README.md`](../README.md))
because the CSV is small (six columns) and the directional win is
immediately obvious.

## Command

```bash
bash benchmarks/osdi-artifact/scripts/run_unmap.sh \
     build 200 10 2048 \
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures
```

Arguments: `<build_dir> <iters> <warmup> <max_mib> <out_root> <fig_root>`.

Wall time: ~25–30 min on the tested baseline.

## Outputs

- `results/unmap_metrics.csv`
- `results/figures/unmap_latency.pdf`

## CSV columns

```
size_mib,
cuda_unmap_mean_us,cuda_unmap_p50_us,cuda_unmap_p95_us,
osdi_unmap_mean_us,osdi_unmap_p50_us,osdi_unmap_p95_us
```

## Reference numbers (tested baseline, `iters=100 warmup=10 max=2048`)

| size_mib | cuda_unmap_mean_us | osdi_unmap_mean_us | speedup |
|---:|---:|---:|---:|
| 16 (smoke) | ~205 | ~59 | 3.5× |
| 64 (smoke) | ~785 | ~200 | 3.9× |
| 512 | 6784 | 1619 | 4.2× |
| 1024 | 13676 | 3220 | 4.2× |
| 2048 | 27344 | 6365 | 4.3× |

The speedup is roughly constant in the 3.5–4.3× band across the whole
sweep, because both paths scale linearly with allocation size; PageMold
skips a fixed-overhead TLB shootdown per call.

## How to interpret

- **Headline columns:** `cuda_unmap_mean_us` vs `osdi_unmap_mean_us`. The
  paper plot is a two-curve line plot, both linear in size, with PageMold's
  curve at ~24 % of cudart's.
- **`do_tlb_flush=true` semantics.** PageMold's `MemUnmap` accepts a
  `do_tlb_flush` flag and the benchmark sets it to `true`, mirroring
  cudart's behavior. Even with the flush requested, PageMold defers it
  out-of-band; cudart serializes it inside the unmap call.
- **p50 closely tracks mean** at all sizes (not the case for create), so
  for unmap mean is a fine summary statistic.

## Common issues

- **`osdi_unmap_mean_us` ≈ `cuda_unmap_mean_us` at all sizes.** The build
  is most likely linked against a stale `libumd.so` or the wrong backend.
  Re-run `INSTALL.md` step 3.
- **Sweep crashes with OOM at 2 GiB.** GPU was already partially in use;
  set `CUDA_VISIBLE_DEVICES` to an idle GPU and rerun.
