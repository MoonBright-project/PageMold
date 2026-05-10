# Requirements

This page documents the hardware and software prerequisites for running the
PageMold artifact. The "Tested baseline" column lists the exact configuration
on which the numbers in [`CLAIMS.md`](CLAIMS.md) were measured; the "Minimum"
column lists what we expect the artifact to work with, even if absolute
numbers will differ.

## Hardware

| Component | Minimum | Tested baseline |
|---|---|---|
| GPU | 1× NVIDIA GPU, compute capability ≥ 7.0 (Volta or newer) | 4× NVIDIA A100 80 GB PCIe |
| GPU memory | ≥ 8 GiB free per GPU | 80 GiB per GPU |
| CPU | x86_64, ≥ 4 cores | (system has many; not a bottleneck) |
| Host RAM | ≥ 16 GiB | 512 GiB |
| Disk | ≥ 5 GiB free for build + traces | — |

### GPU count

- Five of the six paper figures (`map`, `reserve`, `create`, `unmap`,
  `malloc`) need only **one** GPU.
- The multi-GPU map figure (`run_map_multi_gpu.sh`, `figure_map_multi_gpu.md`)
  scales the experiment across `N` GPUs. The default in `run_all.sh` is
  `N = 4`. With fewer GPUs, lower the GPU-count argument; with one GPU only,
  this figure cannot be reproduced.

### Compute capability

PageMold uses CUDA virtual-memory APIs (`cuMemCreate`, `cuMemMap`, …) that
require compute capability ≥ 7.0 (Volta and later). On supported devices the
build defaults to `CMAKE_CUDA_ARCHITECTURES=native`, which auto-detects the
GPU running the build host. To cross-compile, override:

```bash
cmake -S . -B build -DPAGEMOLD_BACKEND=CUDA -DPAGEMOLD_GPU_ARCH="80"
```

(`80` = sm_80 = A100; use `90` for H100, `89` for L40, etc.)

## Software

| Component | Minimum | Tested baseline |
|---|---|---|
| OS | Linux x86_64, glibc ≥ 2.31 | Ubuntu 22.04.4 LTS |
| Kernel | ≥ 5.4 (for CUDA 12.x driver compatibility) | 5.15.0-176-generic |
| NVIDIA driver | ≥ 525 (for CUDA 12.x) | 560.35.03 |
| CUDA Toolkit | 12.0 – 12.6 | 12.6 (V12.6.20) |
| C++ compiler | C++17, GCC ≥ 9 or Clang ≥ 11 | GCC 11.4.0 |
| CMake | ≥ 3.18 (target-property `CUDA_ARCHITECTURES`) | 3.30.0-rc3 |
| Python | ≥ 3.8 (for plotting) | 3.10 |
| Python packages | `matplotlib`, `numpy` | (install via `pip`) |

### NVIDIA driver / kernel module

The benchmarks use the **stock NVIDIA proprietary or open-GPU-kernel-modules
driver**. No custom kernel module needs to be loaded. PageMold links against
`libcuda.so` (driver API) and `libcudart.so` (runtime), and uses headers from
the `kmd/nvgpu/open-gpu-kernel-modules` git submodule purely as a
**header source** — no `insmod` or `modprobe` of a custom module is needed
to run any artifact target.

Verify the driver is loaded:

```bash
$ nvidia-smi --query-gpu=name,driver_version --format=csv
name, driver_version
NVIDIA A100 80GB PCIe, 560.35.03
...

$ lsmod | grep -E "^(nvidia|nvidia_uvm|nvidia_drm)"
nvidia_drm             98304  0
nvidia_uvm           4734976  2
nvidia                9629696  99 nvidia_uvm,nvidia_modeset
```

`nvidia_uvm` must be loaded — PageMold's NVIDIA backend talks to UVM ioctls
for some VA/PT operations. If it is missing, run `sudo modprobe nvidia_uvm`.

### Third-party libraries

PageMold itself has only **one external dependency**: the NVIDIA CUDA Toolkit
(`libcuda`, `libcudart`, headers). All other libraries used by the codebase
(logging, hashing, etc.) are vendored in-tree, and the `kmd/nvgpu` submodule
provides additional NVIDIA UVM/SDK headers needed for the HAL layer.

The Python plotting scripts depend on `matplotlib` and `numpy`. Install with:

```bash
pip install matplotlib numpy
```

## MPS / multi-tenant GPU

`cuInit` will fail with `CUDA_ERROR_MPS_CONNECTION_FAILED` (805) if an MPS
control daemon is configured but unreachable. The benchmark scripts set
`CUDA_MPS_PIPE_DIRECTORY=""` to bypass; if you run the binaries directly,
either export that variable or stop the MPS control daemon
(`echo quit | nvidia-cuda-mps-control`).

## Disk

Approximate sizes:

| Item | Size |
|---|---|
| PageMold source + submodules | ~600 MiB |
| Build directory (`build/`) | ~1.5 GiB |
| Pre-collected malloc traces tarball | 66 MiB extracted (~30 MiB compressed) |
| Optional: HeCBench + CUDA-samples + Rodinia (re-collect path only) | ~22 GiB |
| Result CSVs + figures | < 5 MiB |

The optional 22 GiB is **not required** for paper-figure reproduction; it
only matters if you re-run the trace collection from scratch. See
[`docs/figure_malloc.md`](docs/figure_malloc.md).
