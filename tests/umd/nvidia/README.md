# NVIDIA UMD Tests

NVIDIA tests are organized by purpose:

- `core/`: core UMD behavior and map/export correctness.
- `async/`: allocator + cross-stream + async map/unmap.
- `wrapper/`: CUDA VMM wrapper interposition (`LD_PRELOAD`) path.
- `diag/`: diagnostic gates (`dmesg`/assert checks).
- `scripts/`: smoke and repeat-run helpers.

## Build

From repository root:

```bash
cmake -S . -B build
cmake --build build -j
```

## Test Geometry Baseline

- Minimum granularity is **2MB**.
- VA sizes, map/unmap sizes, and offsets should stay 2MB-aligned.

## CUDA Wrapper Subset (Important)

`LD_PRELOAD` wrapper APIs intentionally implement a strict CUDA VMM subset for OSDI:

- `cuMemCreate` supports only:
  - `type = CU_MEM_ALLOCATION_TYPE_PINNED`
  - `requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE`
  - `location.type = CU_MEM_LOCATION_TYPE_DEVICE`
  - zeroed `allocFlags` and `flags == 0`
  - 2MB-aligned size
- Unsupported combinations are rejected explicitly with `CUDA_ERROR_NOT_SUPPORTED`
  (or `CUDA_ERROR_INVALID_VALUE` for invalid geometry/args), not silently ignored.
- `cuMemAddressReserve` in wrapper mode also rejects fixed-address reserve (`addr != 0`)
  and non-zero flags.

## Run With CTest

### Name regex (`-R`)

```bash
ctest --test-dir build -R 'test_nv_osdi_'
```

### Labels (`-L`)

Registered labels:

- `nv`
- `osdi`
- `core`
- `async`
- `wrapper`
- `diag`

Examples:

```bash
ctest --test-dir build -L 'nv;osdi'
ctest --test-dir build -L 'core|wrapper'
ctest --test-dir build -L 'diag'
```

## List Tests Without Running

```bash
ctest --test-dir build -N -R 'test_nv_osdi_'
ctest --test-dir build -N -L 'core|async|wrapper|diag'
```

## Regression Smoke Set

```bash
ctest --test-dir build -V -R 'test_nv_osdi_core_'
ctest --test-dir build -V -R 'test_nv_osdi_async_'
ctest --test-dir build -V -R 'test_nv_osdi_wrapper_'
```

## Async Isolation

```bash
ctest --test-dir build -V -R test_nv_osdi_async_cross_stream_minimal_same
ctest --test-dir build -V -R test_nv_osdi_async_cross_stream_minimal_cross
```

Interpretation:
- `same` fails: likely map-async kernel/runtime issue.
- `same` passes and `cross` fails: likely cross-stream dependency issue.

## Async Mixed Pressure Curve

```bash
ctest --test-dir build -V -R 'test_nv_osdi_async_cross_stream_mixed_'
```

## Repeat-Run Stability Gate

```bash
tests/umd/nvidia/scripts/run_repeat_map_multi_2mb.sh build 5
```

Optional third arg sets maximum pages per run (default `32`):

```bash
tests/umd/nvidia/scripts/run_repeat_map_multi_2mb.sh build 5 32
```

## One-Command Smoke

```bash
tests/umd/nvidia/scripts/run_osdi_smoke.sh build 5 32
```

Arguments:

- arg1: build dir (default `build`)
- arg2: repeat iterations for `map_multi_2mb` (default `5`)
- arg3: max pages in `map_multi_2mb` (default `32`)
- arg4: include diag tests (`0`/`1`, default `0`)
