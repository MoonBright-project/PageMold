# PageMold Artifact (OSDI '26)

This directory contains the reproduction package for the PageMold paper. It
covers six figures (five GPU virtual-memory micro-benchmarks plus a
trace-driven `cudaMalloc` evaluation) and the scripts that produce them.

The artifact targets a single Linux host with one or more NVIDIA GPUs. No
proprietary data or services are required: the source tree is self-contained
and the malloc traces are distributed as a 66 MiB tarball.

- Concrete claims, expected numbers, and known gaps: [`CLAIMS.md`](CLAIMS.md)
- Hardware / software prerequisites: [`REQUIREMENTS.md`](REQUIREMENTS.md)
- Build instructions from a clean checkout: [`INSTALL.md`](INSTALL.md)
- Per-figure runbooks: [`docs/`](docs/)

> **Tested baseline:** Ubuntu 22.04.4, kernel 5.15.0-176, NVIDIA driver 560.35.03,
> CUDA 12.6, GCC 11.4, CMake 3.30, 4× NVIDIA A100 80 GB PCIe.

## Repository layout

```
benchmarks/osdi-artifact/
├── README.md              ← this file
├── CLAIMS.md              ← what each figure claims; expected numbers
├── REQUIREMENTS.md        ← HW / SW prerequisites
├── INSTALL.md             ← build from a clean machine
├── docs/                  ← per-figure runbooks (paper figure ↔ command)
├── micro/                 ← micro-benchmark sources (CUDA)
├── malloc_eval/           ← LD_PRELOAD interceptor + trace replay
├── scripts/               ← one-shot scripts for each figure + run_all.sh
├── configs/               ← shared env files
└── results/               ← CSV + PDF land here after a run
```

The two artifact entry points:

1. **Micro-benchmarks** — `scripts/run_*.sh` wrap the binaries under
   `micro/` and emit `results/<name>_metrics.csv` plus a PDF in
   `results/figures/`.
2. **`cudaMalloc` replay** — `malloc_eval/` builds an LD_PRELOAD
   interceptor and a replay tool. Pre-collected traces ship separately
   (see [`docs/figure_malloc.md`](docs/figure_malloc.md)).

---

## Getting Started Instructions (≈ 30 min)

This section verifies that the build is correct and that PageMold's allocator
path actually runs on your GPU. Total wall time: ~10 min build + a few
minutes for the unmap-latency sweep. If both succeed you have a working
artifact and can move to the Detailed Instructions.

### 1. Prerequisites check

You need a working CUDA 12.x toolchain, an NVIDIA driver compatible with it,
and one A100-class (or newer) GPU visible to `nvidia-smi`. See
[`REQUIREMENTS.md`](REQUIREMENTS.md) for the full list; quick check:

```bash
nvidia-smi | head -3
nvcc --version | tail -2
cmake --version | head -1
```

### 2. Build PageMold

From the repository root:

```bash
git submodule update --init --recursive
cmake -S . -B build -DPAGEMOLD_BACKEND=CUDA -DBUILD_TESTS=ON
cmake --build build -j
```

Detailed instructions, including KMD module setup and common errors, are in
[`INSTALL.md`](INSTALL.md).

### 3. Run the smoke benchmark (`unmap_latency`)

`unmap_latency` measures the latency of releasing a previously mapped GPU
allocation. It is the cleanest single-figure demonstration of PageMold's win
(no TLB flushes on unmap path), and the CSV has only six columns.

From the repository root:

```bash
bash benchmarks/osdi-artifact/scripts/run_unmap.sh \
     build 20 5 2048 \
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures
```

Arguments are: `<build_dir> <iters> <warmup> <max_mib> <out_root> <fig_root>`.
At `iters=20, warmup=5, max_mib=2048` the sweep finishes in a few minutes on
the tested baseline. Increase `iters` (e.g. 200) for tighter confidence
intervals when reproducing the paper plot.

### 4. Expected output

The script prints CSV rows to stdout as it runs and writes:

- `benchmarks/osdi-artifact/results/unmap_metrics.csv`
- `benchmarks/osdi-artifact/results/figures/unmap_latency.pdf`

CSV header:

```
size_mib,cuda_unmap_mean_us,cuda_unmap_p50_us,cuda_unmap_p95_us,osdi_unmap_mean_us,osdi_unmap_p50_us,osdi_unmap_p95_us
```

A successful smoke run shows PageMold's `osdi_unmap_mean_us` clearly below
cudart's `cuda_unmap_mean_us` for sizes ≥ 16 MiB. Reference numbers from the
tested baseline (5 warmup, 5 iters, 64 MiB):

| size_mib | cuda_unmap_mean_us | osdi_unmap_mean_us | speedup |
|---:|---:|---:|---:|
| 16 | 205 | 59 | 3.5× |
| 64 | 785 | 200 | 3.9× |

A 200-iter sweep up to 2 GiB gives smoother curves; expect a steady 3–4×
gap above ~16 MiB for both 20-iter and 200-iter runs. If `osdi_unmap_mean_us`
is comparable to or larger than `cuda_unmap_mean_us` at every size, the
build is most likely linked against the wrong UMD backend — see the
troubleshooting section in `INSTALL.md`.

The PDF in `results/figures/unmap_latency.pdf` corresponds to Figure XX in
the paper (see [`docs/figure_unmap.md`](docs/figure_unmap.md) for the exact
mapping and a side-by-side reference plot).

---

## Detailed Instructions

### Reproducing every paper figure

The wrapper script `scripts/run_all.sh` runs all five micro-benchmark figures
end-to-end:

```bash
bash benchmarks/osdi-artifact/scripts/run_all.sh \
     build \
     200 \                # iters
     10 \                 # warmup
     2048 \               # max_mib
     benchmarks/osdi-artifact/results \
     benchmarks/osdi-artifact/results/figures \
     4                    # GPU count for the multi-GPU figure
```

This produces, in `benchmarks/osdi-artifact/results/figures/`:

| File | Paper figure | Runbook |
|---|---|---|
| `map_latency.pdf` | Map latency vs size | [`docs/figure_map.md`](docs/figure_map.md) |
| `reserve_latency.pdf` | VA reservation latency | [`docs/figure_reserve.md`](docs/figure_reserve.md) |
| `create_latency.pdf` | Allocation create latency | [`docs/figure_create.md`](docs/figure_create.md) |
| `unmap_latency.pdf` | Unmap latency (TLB flush avoidance) | [`docs/figure_unmap.md`](docs/figure_unmap.md) |
| `map_multi_gpu.pdf` | Multi-GPU map scaling | [`docs/figure_map_multi_gpu.md`](docs/figure_map_multi_gpu.md) |

End-to-end wall time on the tested baseline: ~2.5 hours at the parameters
above. Each figure also has a standalone wrapper (`run_<name>.sh`) so you
can rerun a single one without redoing the whole sweep.

### `cudaMalloc` evaluation (Figure XX)

The `cudaMalloc` evaluation replays 485 traces collected from CUDA Samples
and HeCBench through both `cudaMalloc` and PageMold's `pm_malloc`, then
plots the per-benchmark speedup distribution.

The traces ship separately because they require a non-trivial collection
pipeline (LD_PRELOAD interceptor + Rodinia data + Makefile parser). See:

- [`docs/figure_malloc.md`](docs/figure_malloc.md) — how to fetch the
  pre-collected tarball and run the replay
- `malloc_eval/scripts/download_eval_data.sh` — fetches the trace tarball
  and (optionally) the source trees needed to re-collect

Re-running the collection from scratch is **not** required for paper-figure
reproduction; the artifact treats trace collection as upstream input.

---

## Artifact claims

Concrete, per-figure claims and known caveats are in
[`CLAIMS.md`](CLAIMS.md). High level:

- The five micro-benchmarks reproduce the directional claims of the paper
  (PageMold beats cudart on map / unmap / reserve / multi-GPU map; create is
  slightly slower in isolation, as discussed in §X of the paper).
- Absolute latencies depend on GPU SKU, driver version, and PCIe topology.
  Numbers in `CLAIMS.md` are from the tested baseline.
- The `cudaMalloc` replay reproduces the per-benchmark speedup distribution
  but uses pre-collected traces; the trace collection itself is not part of
  the AE workflow.

---

## Troubleshooting

`INSTALL.md` covers build-time issues. A few runtime ones common to the
benchmarks:

- **`cuInit failed: 805 (CUDA_ERROR_MPS_CONNECTION_FAILED)`** — set
  `CUDA_MPS_PIPE_DIRECTORY=""` in the environment, or stop the running MPS
  control daemon.
- **`free_va_range: benign cleanup miss (rmStatus=0x1e)`** warnings — these
  are expected during teardown of the bootstrap arena and do not affect
  measurements.
- **Multi-GPU figure crashes with `CUDA_ERROR_INVALID_DEVICE`** — the host
  has fewer than the requested GPU count. Lower the last argument to
  `run_all.sh` / `run_map_multi_gpu.sh` to your actual count.

---

## Reference

If you use this artifact, please cite the PageMold paper (citation TBD on
camera-ready). Bug reports and questions: file a GitHub issue against this
repository.
