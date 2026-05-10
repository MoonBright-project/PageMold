# Installation

This page walks through building PageMold and the OSDI artifact targets from a
clean checkout on a host that already meets the prerequisites in
[`REQUIREMENTS.md`](REQUIREMENTS.md). For the tested baseline (Ubuntu 22.04.4
+ CUDA 12.6 + NVIDIA driver 560.35.03 + 4× A100 80 GB) the steps below
complete in ~10 minutes.

## 1. Install host dependencies

On a fresh Ubuntu 22.04 host:

```bash
sudo apt update
sudo apt install -y build-essential git cmake python3-pip
pip3 install --user matplotlib numpy
```

You also need a working NVIDIA driver and CUDA 12.x toolkit. If they are not
already present, follow the official NVIDIA instructions
(https://developer.nvidia.com/cuda-12-6-0-download-archive). At a minimum
`nvidia-smi`, `nvcc`, and `/usr/local/cuda/lib64/libcudart.so` must resolve.

Sanity check:

```bash
nvcc --version | tail -2
nvidia-smi | head -3
gcc --version | head -1
cmake --version | head -1
```

## 2. Clone the repository and submodules

The artifact lives inside the PageMold repository. The NVIDIA HAL builds
against headers exported by the `open-gpu-kernel-modules` repository, which
is tracked as a git submodule under `kmd/nvgpu/open-gpu-kernel-modules`.

```bash
git clone <repo-url> PageMold
cd PageMold
git submodule update --init --recursive
```

After this step, `kmd/nvgpu/open-gpu-kernel-modules/kernel-open/` and
`kmd/nvgpu/open-gpu-kernel-modules/src/common/sdk/` must be populated. If
they are empty, the CMake configure step in §3 will fail with missing
header errors.

## 3. Configure and build

Important flags:

- `-DPAGEMOLD_BACKEND=CUDA` — selects the NVIDIA backend (the OSDI
  artifact targets CUDA only). `HIP` is also accepted and builds a
  working soft path on ROCm 6.x via the HIP runtime VMM, but no paper
  figure uses it; the KMD fast path is scaffolded behind
  `-DPAGEMOLD_AMD_KMD_READY=ON` and is not wired up.
- `-DBUILD_BENCHMARKS=ON` — **required**; the artifact `micro/` and
  `malloc_eval/` targets live under `benchmarks/`, which is gated off by
  default.
- `-DBUILD_TESTS=ON` — optional, enables the ctest-based regression
  suite. Useful for `INSTALL.md` step 5.
- `-DPAGEMOLD_GPU_ARCH=<sm>` — optional. Defaults to `native`
  (auto-detect). Override to e.g. `80` for A100, `90` for H100 when
  cross-building.

```bash
cmake -S . -B build \
      -DPAGEMOLD_BACKEND=CUDA \
      -DBUILD_BENCHMARKS=ON \
      -DBUILD_TESTS=ON
cmake --build build -j
```

A clean build on the tested baseline takes 6–8 minutes on 16 cores. The
key outputs to verify:

```
build/pagemold/src/backend/nv/libumd.so
build/pagemold/src/backend/nv/libhal.so
build/pagemold/src/backend/nv/libpagemold_cuda.so
build/benchmarks/osdi-artifact/micro/{create,map,reserve,unmap,map_multi_gpu,malloc}_latency
build/benchmarks/osdi-artifact/malloc_eval/malloc_replay
build/benchmarks/osdi-artifact/malloc_eval/intercept/libcuda_malloc_intercept.so
```

## 4. Smoke test (≈ 30 seconds)

A minimal end-to-end check that the build is wired up correctly:

```bash
build/benchmarks/osdi-artifact/micro/unmap_latency 5 2 64 2>/dev/null \
  | grep -v '^\['
```

Expected output (numbers vary, sign of speedup should not):

```
BENCH_CONFIG,iters=5,warmup=2,page_size_mib=2,max_mib=64,kind=unmap,points=3
size_mib,cuda_unmap_mean_us,cuda_unmap_p50_us,cuda_unmap_p95_us,osdi_unmap_mean_us,osdi_unmap_p50_us,osdi_unmap_p95_us
2,26,...,19,...
16,205,...,59,...
64,785,...,200,...
```

If you see PageMold's `osdi_unmap_mean_us` clearly below `cuda_unmap_mean_us`
at 16 / 64 MiB, the build is working. Continue to the
[`README.md`](README.md) Getting Started section to run the full sweep.

## 5. (Optional) Run the regression test suite

```bash
ctest --test-dir build -L 'nv'
```

This runs the same NVIDIA-backend unit tests that PageMold CI runs. They
take a couple of minutes on the tested baseline and exercise correctness of
the UMD primitives independently of the artifact micro-benchmarks.

## Troubleshooting

### `nvcc` not found during configure

CUDA Toolkit is not on `PATH` or not installed. Ensure
`/usr/local/cuda/bin` is on `PATH` and that `which nvcc` resolves before
running CMake.

### `cuInit failed: 805 (CUDA_ERROR_MPS_CONNECTION_FAILED)`

An MPS control daemon is configured but not reachable. Either set
`CUDA_MPS_PIPE_DIRECTORY=""` in the environment, or stop the daemon with
`echo quit | nvidia-cuda-mps-control`.

### `[NVIDIA Backend] free_va_range: benign cleanup miss (rmStatus=0x1e)`

Expected during teardown of the bootstrap arena. This is a warning, not an
error, and does not affect measurements.

### Build fails with "no such file or directory" for headers under `kmd/nvgpu/...`

The git submodule was not initialized. Re-run
`git submodule update --init --recursive` from the repository root.

### `osdi_unmap_mean_us` is comparable to or larger than `cuda_unmap_mean_us`

This indicates the benchmark binary is not actually exercising the PageMold
UMD path. Most common causes:

- The build was configured with the wrong backend. Re-run the CMake step
  with `-DPAGEMOLD_BACKEND=CUDA` and verify `libumd.so` was produced.
- `nvidia_uvm` kernel module is not loaded. Run `sudo modprobe nvidia_uvm`
  and rerun.

### CMake error: `Selected backend is CUDA, but 'nvcc' was not found`

The `enable_language(CUDA)` step could not locate `nvcc`. Confirm the CUDA
Toolkit is installed and on `PATH` before invoking CMake. If multiple CUDA
versions are installed, pin one with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc`.

### Benchmark binaries don't exist under `build/benchmarks/`

`-DBUILD_BENCHMARKS=ON` was not passed to CMake. Re-configure with the
flag. The `benchmarks/` subdirectory is intentionally gated off so a
default `cmake -S . -B build` build does not pull in CUDA benchmark
sources.
