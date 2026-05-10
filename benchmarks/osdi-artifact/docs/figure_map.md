# Figure: Map latency

Reproduces the **map-latency** figure from the paper: the cost of mapping a
previously created allocation onto a reserved VA range, as a function of the
allocation size. PageMold's `MemMapPtePop` writes the per-page PTEs directly
from user space and skips the cudart RM round-trip, so its mapping latency
is roughly constant across sizes.

## Command

```bash
bash benchmarks/osdi-artifact/scripts/run_map.sh \
     build 200 10 2048 \
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures
```

Arguments: `<build_dir> <iters> <warmup> <max_mib> <out_root> <fig_root>`.

Wall time: ~30–40 min on the tested baseline (200 iters across 8 size
points, both `osdi_trigger=all` and `osdi_trigger=range` runs).

## Outputs

- `results/map_metrics_all.csv` — sweep with `osdi_trigger=all`
  (write all PTEs from a single host buffer)
- `results/map_metrics_range.csv` — sweep with `osdi_trigger=range`
  (chunked submission)
- `results/map_metrics.csv` — the better of the two, picked
  automatically by the wrapper script
- `results/figures/map_latency.pdf` — paper-style plot

## CSV columns

```
size_mib,
cuda_setup_mean_us,cuda_setup_p50_us,cuda_setup_p95_us,
cuda_trigger_mean_us,cuda_trigger_p50_us,cuda_trigger_p95_us,
cuda_map_mean_us,cuda_map_p50_us,cuda_map_p95_us,
osdi_setup_mean_us,osdi_setup_p50_us,osdi_setup_p95_us,
osdi_trigger_mean_us,osdi_trigger_p50_us,osdi_trigger_p95_us,
osdi_trigger_gpu_mean_us,osdi_trigger_gpu_p50_us,osdi_trigger_gpu_p95_us,
osdi_map_mean_us,osdi_map_p50_us,osdi_map_p95_us
```

The paper plots **`*_trigger_mean_us`** (the mapping commit time, excluding
host-side setup like handle creation). `*_setup_*` are reported for
transparency but not the headline number.

## Reference numbers (tested baseline, `iters=100 warmup=10 max=2048`)

| size_mib | cuda_trigger_mean_us | osdi_trigger_mean_us | speedup |
|---:|---:|---:|---:|
| 64 | ~1090 | ~13 | ~85× |
| 2048 | (see results/map_metrics.csv) | ~12-15 | ≫100× |

The cudart trigger latency grows ~linearly with size; PageMold trigger
latency stays near-constant in the 12–15 µs band.

## How to interpret

- **Headline column for paper Figure (TBD):** `osdi_trigger_mean_us` vs
  `cuda_trigger_mean_us` per size_mib row. The plot shows the gap widening
  as size grows.
- **`osdi_trigger=all` vs `osdi_trigger=range`**: two PT-commit strategies.
  The wrapper runs both and `plot_map.py` picks the one with the lower
  trigger time at the largest size, which is what gets stored in
  `map_metrics.csv`.
- **`osdi_setup_mean_us = 0`**: PageMold's setup is folded into the trigger
  measurement window; this is by construction, not a measurement bug.
- **GPU-side trigger time** (`osdi_trigger_gpu_*`): wall time from the
  perspective of an event recorded on the GPU stream, not the CPU. Should
  closely track CPU `osdi_trigger_*` since the PTE write is a memcpy.

## Environment / flags used by the script

- `PAGEMOLD_PROFILE_PTEPOP_EVENT=1` — enables CUDA-event timing of the PTE
  population kernel, which is what populates `osdi_trigger_gpu_*`.

## Common issues

- **`osdi_trigger_mean_us` is similar to or larger than `cuda_trigger_mean_us`.**
  Check that `nvidia_uvm` is loaded and that the build was configured with
  `-DPAGEMOLD_BACKEND=CUDA` (`INSTALL.md` troubleshooting).
- **Sweep takes much longer than expected.** Drop `iters` to 50 for a
  smoke run, then return to 200 once the trends are confirmed.
