# Benchmarks

This directory contains single-node microbenchmarks for PageMold OSDI VMM paths.
Legacy simulation and multi-machine artifacts were removed during refactor cleanup.

## OSDI VMM

Wrapper semantics used by these benches follow a strict CUDA VMM subset:
- `cuMemCreate`: 2MB-aligned allocations only; pinned/device-local/no-shareable-handle subset.
- Unsupported `CUmemAllocationProp`/flags are rejected explicitly (`NOT_SUPPORTED` / `INVALID_VALUE`).
- `cuMemAddressReserve`: wrapper path rejects fixed-address reserve and non-zero flags.

- `osdi/vmm/bench_vmm_reserve`
  - Reserve-only microbench (`cuMemAddressReserve` vs `MemAddressReserveEx`).
- `osdi/vmm/bench_vmm_create`
  - Create-only microbench (`cuMemCreate` vs `MemCreateWithPFN`) on chunk sizes
    `2/4/8/16/32/64/128/256 MiB`.
- `osdi/vmm/bench_vmm_map`
  - Map-only microbench: map by 2 MiB chunks, trigger once (`SetAccess`) per range.
- `osdi/vmm/bench_vmm_unmap`
  - Unmap-only microbench: map range first, then time range unmap.
- `osdi/vmm/bench_vmm_map_multi_gpu`
  - 4-GPU parallel map-time benchmark for CUDA VMM vs OSDI map path.
- `osdi/vmm/run_vmm_bench.sh`
  - Unified launcher for reserve/create/map/unmap VMM benchmarks (+ optional 4-GPU map run).
- `osdi/run_osdi_baseline_suite.sh`
  - Runs async stress tests + OSDI map repeat gate + VMM baseline in one command,
    and writes all logs under a timestamped folder in `benchmarks/osdi/results/`.

Build:
```bash
cmake -S . -B build -DPAGEMOLD_BACKEND=CUDA -DBUILD_TESTS=ON -DBUILD_BENCHMARKS=ON
cmake --build build -j
```

Run (examples):
```bash
./build/benchmarks/osdi/vmm/bench_vmm_reserve 200 20 2048
./build/benchmarks/osdi/vmm/bench_vmm_create 200 20 256
./build/benchmarks/osdi/vmm/bench_vmm_map 200 20 2048 range
./build/benchmarks/osdi/vmm/bench_vmm_unmap 200 20 2048
./build/benchmarks/osdi/vmm/bench_vmm_map_multi_gpu 200 20 4 2048
./benchmarks/osdi/vmm/run_vmm_bench.sh build
./benchmarks/osdi/run_osdi_baseline_suite.sh build 5 32 200 20 2048 256

# Optional multi-GPU from unified runner
RUN_MULTI_GPU=1 MULTI_GPUS=4 MULTI_SIZE_MIB=2048 ./benchmarks/osdi/vmm/run_vmm_bench.sh build
```

`run_osdi_baseline_suite.sh` arguments:
- `arg1`: build dir (default `build`)
- `arg2`: repeat runs for `map_multi_2mb` gate (default `5`)
- `arg3`: max pages for OSDI map tests (default `32`)
- `arg4..7`: VMM benchmark `iters warmup max_mib max_create_mib`

## Malloc

- `osdi/malloc/cuda_malloc_latency`
  - Measures `cudaMalloc` latency from 2 MiB to 2 GiB (x2 each step), with warmup.
- `osdi/malloc/osdi_async_dual_stream`
  - Dual-stream async alloc/free A/B: `cudaMallocAsync` vs PageMold OSDI `pm_malloc_async`,
    and prints allocator stats (`cache_hit`, `slab_hit`, `slab_pages`, `inflight`, `live`, `cached`).
- `osdi/malloc/osdi_async_thread_stress`
  - Multi-thread stress benchmark for OSDI async allocator. Each thread owns one CUDA stream
    and runs alloc/memset/free loops to exercise contention and callback backlog.
- `osdi/malloc/osdi_async_fragmentation_stress`
  - Fragmentation stress for async alloc/free under a bounded budget (default 10 GiB).
    Uses tens-of-MiB size classes and periodic large-probe alloc to detect fragmentation-like failures.
    Supports `--mode osdi|cuda|both` for side-by-side behavior checks.

Run:
```bash
./build/benchmarks/osdi/malloc/cuda_malloc_latency
# optional: iterations warmup
./build/benchmarks/osdi/malloc/cuda_malloc_latency 100 10

# optional: iterations bytes_per_alloc --streams N
./build/benchmarks/osdi/malloc/osdi_async_dual_stream 1000 262144 --streams 4

# optional: threads iters bytes_per_alloc
./build/benchmarks/osdi/malloc/osdi_async_thread_stress 8 1000 65536

# optional:
#   --mode osdi|cuda|both
#   --budget-gb N --iters N --warmup N
#   --size-min-mb N --size-max-mb N --size-step-mb N
#   --probe-mb N --probe-interval N
./build/benchmarks/osdi/malloc/osdi_async_fragmentation_stress --mode both --budget-gb 10 --iters 3000 --warmup 300
```

## OSDI Paper Figures

- `osdi/paper/driver_api/run_driver_api_figs.sh`
  - Collects measured reserve/create/map/unmap primitive latency and renders
    paper-ready driver API figures.

Run:
```bash
./benchmarks/osdi/paper/driver_api/run_driver_api_figs.sh build 100 10 2048
# or run all configured paper figure pipelines
./benchmarks/osdi/paper/scripts/run_osdi_paper_figs.sh build 100 10 2048
```
