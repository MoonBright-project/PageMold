# AMD UMD Tests

AMD GPU backend tests for PageMold, testing the UMD API path:
HAL (DRM/KFD ioctls) → UMD (gPGT export / PTE pop kernels) → data verification.

Current policy:
- no HIP VMM fallback in the AMD UMD map path
- `test_amd_umd_flat_gpgt` remains the direct validation of the OSDI bootstrap path
- generic `MemMapPtePop*` tests only support flat gPGT exports with `leaf_level=2 / 2MB-slot`
- if bootstrap/export returns `leaf_level=3` (`4KB-slot` PTB layout), the raw AMD path returns `NotImplemented`
- AMD raw map currently relies on a dedicated high-VA arena and per-`1GB` slice `2MB` warm-up to keep export on the `leaf_level=2 / 2MB-slot` path
- allocator-level async semantics are currently conservative: the slow path still flushes eagerly and synchronizes the stream for correctness

## Quick Start

```bash
# From PageMold project root:
cmake --preset amd-debug
cmake --build --preset amd-debug
ctest --preset amd-all
```

Or manually:

```bash
cmake -DPAGEMOLD_BACKEND=HIP -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTS=ON -B build-amd
cmake --build build-amd -j$(nproc)
ctest --test-dir build-amd --output-on-failure
```

## Prerequisites

| Requirement | Details |
|-------------|---------|
| ROCm | ≥ 5.4, with HIP runtime and hipcc |
| AMD GPU | GFX9+ (MI100/MI200/MI300 series) |
| KMD patch | `0001-moon-sacred-va-pd-export.patch` applied to amdgpu driver |
| Device nodes | `/dev/kfd` and `/dev/dri/renderD128` accessible |
| Libraries | `libdrm`, `libdrm_amdgpu` (dev packages) |
| Module params | `moon_mmio_enable=1`, `moon_target_comm`, `moon_mmio_mode` |

## Test Inventory

Tests are ordered from simplest (no GPU kernel) to most complex (multi-page data verification):

| # | Test Name | What It Tests | GPU Required |
|---|-----------|---------------|:---:|
| 1 | `test_amd_umd_page_geometry` | GFX9 PTE constants, `PageShiftFromSize` | No |
| 2 | `test_amd_umd_error_handling` | Invalid params, `GetLastError`/`ClearLastError` | Init only |
| 3 | `test_amd_umd_address_reserve` | VA reservation/free, alignment validation | Init only |
| 4 | `test_amd_umd_mem_create_pfn` | `MemCreateWithPFN` handle fields, PTE payload | Yes |
| 5 | `test_amd_umd_mem_create_contig` | `MemCreateContig` contig handle fields | Yes |
| 6 | `test_amd_umd_export_user_pgt` | gPGT export via PRIME FD + HIP import | Yes (KMD) |
| 7 | `test_amd_umd_map_2mb_fast` | Single 2MB fast-path map + data verify; skips unless export returns `leaf_level=2 / 2MB-slot` | Yes |
| 8 | `test_amd_umd_map_multi_2mb` | Multi-page map + data verify for the supported `pages=2/4` cases; `pages=8` remains diagnostic-only via `PAGEMOLD_TEST_PROBE_LEAF_LEVEL3=1` | Yes |
| 9 | `test_amd_umd_memcopy_raw` | Raw copy after map; skips unless export returns `leaf_level=2 / 2MB-slot` | Yes |
| 10 | `test_amd_umd_map_async` | Async map on `hipStream_t`; skips unless export returns `leaf_level=2 / 2MB-slot` | Yes |
| 11 | `test_amd_umd_map_contig_raw` | Contig map + data verify; skips unless export returns `leaf_level=2 / 2MB-slot` | Yes |
| 12 | `test_amd_umd_tlb_flush` | `MemTlbFlush` after map; skips unless export returns `leaf_level=2 / 2MB-slot` | Yes |
| 13 | `test_amd_umd_flat_gpgt` | `BOOTSTRAP_MAP (0x5B)` builds gPGT shadow window and GPU-reads target PT leafs | Yes (KMD) |

All tests use CTest label `amd;osdi;core` and SKIP_RETURN_CODE 77.

## Running Tests

### All AMD tests

```bash
ctest --preset amd-all
# or
ctest --test-dir build-amd --output-on-failure
```

### Single test

```bash
ctest --test-dir build-amd -R test_amd_umd_map_2mb_fast -V
```

### Minimal AMD acceptance

```bash
./build-amd/tests/umd/amd/test_amd_umd_export_user_pgt
./build-amd/tests/umd/amd/test_amd_umd_map_2mb_fast
./build-amd/tests/umd/amd/test_amd_umd_map_multi_2mb
./build-amd/tests/umd/amd/test_amd_umd_map_contig_raw
./build-amd/tests/umd/amd/test_amd_umd_tlb_flush
```

### Probe the unsupported wider range path

```bash
PAGEMOLD_TEST_PROBE_LEAF_LEVEL3=1 PAGEMOLD_TEST_MAX_PAGES=8 \
  ./build-amd/tests/umd/amd/test_amd_umd_map_multi_2mb
```

### By label

```bash
ctest --test-dir build-amd -L "amd"        # all AMD tests
ctest --test-dir build-amd -L "amd.*core"  # AMD core tests
```

### Smoke script

```bash
./tests/umd/amd/run_amd_smoke.sh build-amd-debug
```

### Regression script (recommended)

```bash
./scripts/regression.sh --platform=amd                    # full regression
./scripts/regression.sh --platform=amd --suite=core       # core only
./scripts/regression.sh --platform=amd --repeat=5         # stability gate
./scripts/regression.sh --platform=amd --skip-build       # skip cmake
```

### List tests without running

```bash
ctest --test-dir build-amd -N
ctest --test-dir build-amd -N -R "test_amd_"
```

## Debugging Tips

### Increase log verbosity

```bash
PAGEMOLD_LOG_LEVEL=debug ./build-amd-debug/tests/umd/amd/test_amd_umd_map_2mb_fast
```

### Select specific GPU

```bash
HIP_VISIBLE_DEVICES=0 ctest --test-dir build-amd -R test_amd_umd_map_2mb_fast
```

### Disable SDMA (if DMA copy issues)

```bash
HSA_ENABLE_SDMA=0 ctest --test-dir build-amd
```

### Check KMD MOON module status

```bash
# Verify moon_mmio_enable is active
cat /sys/module/amdgpu/parameters/moon_mmio_enable

# Check dmesg for MOON ioctl messages
sudo dmesg | grep -i moon
```

### Common failures

| Error | Likely Cause |
|-------|-------------|
| `hipInit failed` | No AMD GPU or ROCm not installed |
| `MemCreateWithPFN failed` | KMD MOON patch not applied |
| `MemExportUserPageTable failed` | PD BO export ioctl (0x58) unavailable |
| `hipMemcpy H2D failed` | Page table not correctly populated |
| `MemMapPtePop failed` | PTE pop kernel launch failed; check gPGT pointer |
| `NotImplemented` on raw map | bootstrap/export did not stay on `leaf_level=2 / 2MB-slot` |

### Run under GDB

```bash
gdb --args ./build-amd-debug/tests/umd/amd/test_amd_umd_export_user_pgt
```

### Run under rocprof

```bash
rocprof --hip-trace ./build-amd-debug/tests/umd/amd/test_amd_umd_map_2mb_fast
```

## Adding a New Test

1. Create `test_amd_umd_<name>.cpp` in this directory
2. Include `<hip/hip_runtime_api.h>` and `"umd_api.h"`
3. Add `PAGEMOLD_USE_HIP` compile definition
4. Use the standard HIP init block:
   ```cpp
   hipError_t herr = hipInit(0);
   if (herr != hipSuccess) {
       std::printf("SKIP: hipInit failed: %d\n", static_cast<int>(herr));
       return 77;
   }
   herr = hipSetDevice(0);
   if (herr != hipSuccess) {
       std::printf("SKIP: hipSetDevice failed: %d\n", static_cast<int>(herr));
       return 77;
   }
   ```
5. Print `OK` on success, return 0; return 77 for skip, 1 for failure
6. Add to `CMakeLists.txt`:
   ```cmake
   add_amd_umd_test(test_amd_umd_<name> test_amd_umd_<name>.cpp)
   ```
   This automatically adds include paths, `PAGEMOLD_USE_HIP`, links `umd` + `hip::host`, sets labels `amd;osdi;core`, and configures SKIP_RETURN_CODE 77.
7. Rebuild and run: `cmake --build --preset amd-debug && ctest --preset amd-all`
