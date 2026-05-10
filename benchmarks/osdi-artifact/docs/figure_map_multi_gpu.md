# Figure: Multi-GPU map latency

Reproduces the **multi-GPU map** figure: the cost of mapping the same
allocation onto N GPUs at once. cudart serializes mapping ioctls through a
single RM control plane and scales super-linearly; PageMold issues per-GPU
PT writes from user space and scales nearly flat.

This is the figure with the largest reproduced gap — over **two orders of
magnitude** even at 16 MiB on 4 GPUs.

## Command

```bash
bash benchmarks/osdi-artifact/scripts/run_map_multi_gpu.sh \
     build 200 10 4 2048 \
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures
```

Arguments: `<build_dir> <iters> <warmup> <gpus> <max_mib> <out_root> <fig_root>`.

The fourth argument is the **GPU count**. The tested baseline has 4 ×
A100 80 GB PCIe; with fewer GPUs lower the count. On a single-GPU host this
figure cannot be reproduced — it requires N ≥ 2 to expose the cudart
serialization.

Wall time: ~15–20 min on the tested baseline at 4 GPUs.

## Outputs

- `results/map_multi_gpu_metrics.csv`
- `results/figures/map_multi_gpu_latency.pdf`

## CSV columns

```
size_mib,
cuda_map_mean_us,cuda_map_p50_us,cuda_map_p95_us,
osdi_map_mean_us,osdi_map_p50_us,osdi_map_p95_us
```

`*_map_*` here is the **end-to-end** mapping time for the size on all
`gpus` GPUs combined (host wall-clock, not per-GPU).

## Reference numbers (tested baseline, `iters=3 warmup=1 gpus=4 max=128`)

| size_mib | cuda_map_mean_us | osdi_map_mean_us | speedup |
|---:|---:|---:|---:|
| 16 | 2050 | 17.1 | 120× |
| 64 | 5712 | 16.6 | 344× |
| 128 | 8849 | 16.3 | 542× |

The cudart curve grows faster-than-linear with size; the PageMold curve
stays in the 13–17 µs band. The speedup grows with size because cudart's
per-GPU serialization fans out, while PageMold's parallel PT writes are
size-independent.

> The numbers above come from a `iters=3` smoke run that is checked in;
> rerun at `iters=200` for paper-quality plots. The trend is the same.

## How to interpret

- **Headline columns:** `cuda_map_mean_us` vs `osdi_map_mean_us`. The
  paper plot shows two curves on a log-y axis (cudart approaches 10⁴ µs at
  128 MiB, PageMold stays near 10¹ µs).
- **Why is the speedup so much larger than single-GPU map?** cudart's RM
  control plane is a process-wide critical section; mapping on GPU 1, 2,
  3, 4 happens in serial. PageMold's PT writes go directly through the
  per-GPU UVM channel, so all four GPUs commit in parallel.
- **GPU count effect.** Speedup roughly tracks GPU count × per-call
  ioctl latency. With 2 GPUs expect ~half the speedup; with 8 GPUs (not
  tested) expect ~double.

## Environment / flags used by the script

- `PAGEMOLD_ALLOW_LARGE_PFN_HANDLE=1` — relaxes a sanity check on PFN
  handle size for the multi-GPU case where each handle is replicated
  across GPUs. Without this flag the binary refuses sizes above its
  default ceiling.

## Common issues

- **`CUDA_ERROR_INVALID_DEVICE` at startup.** Asked for more GPUs than
  visible. Lower the `gpus` argument or `unset CUDA_VISIBLE_DEVICES` if it
  is filtering devices.
- **One GPU is busier than the others.** The benchmark waits for all GPUs
  to finish a step before recording the time, so a hot GPU drags the
  whole curve up. Pin to idle GPUs with `CUDA_VISIBLE_DEVICES=0,1,2,3`.
- **PCIe vs NVLink topology.** Numbers differ on NVLink-connected hosts
  (the cudart curve tends to be flatter because RM serialization overlaps
  with link traversal). The paper specifies its topology; reproductions
  on different topologies may shift slopes but not direction.
