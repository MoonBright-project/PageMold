# PageMold

PageMold is a UMD-focused GPU virtual-memory research codebase for reproducing the OSDI/DeFT UMD path with explicit APIs and backend separation across NVIDIA and AMD.

## Current Scope

- UMD API-first design (`pagemold/include/umd_api.h`)
- NVIDIA backend implements:
  - OSDI-style user-managed leaf page-table path (`MemMapPtePop`/`MemUnmap`)
- AMD/HIP backend implements the OSDI primitive path:
  - flat gPGT bootstrap/export
  - PFN-backed and contiguous memory handles
  - GPU-side `MemMapPtePop*` leaf updates
  - explicit `MemTlbFlush`
  - current raw leaf-update contract is intentionally narrow:
    - bootstrap/export must return `leaf_level=2`
    - the exported flat gPGT slot coverage must be `2MB`
    - `leaf_level=3` / `4KB-slot` export is currently `NotImplemented`
    - current AMD bring-up assumes a dedicated high-VA raw arena plus `1GB` slice warm-up so the exported leaf stays on the `2MB-slot` path
    - the validated AMD raw-map regression set currently includes single-page `2MB`, multi-page `pages=2`, multi-page `pages=4`, contiguous map, raw copy, and explicit TLB flush
- AMD async allocator slow path is currently conservative:
  - it uses `MemMapPtePopAsync`, but still performs eager flush + stream sync for correctness
  - flush amortization / full overlap semantics from `osdi.tex` are not finished yet
- OSDI internals may still use 4KB structures where required
- ICML-specific lane is maintained separately in branch `icml/nv-drv`

## Build

```bash
cmake -S . -B build -DPAGEMOLD_BACKEND=CUDA -DBUILD_TESTS=ON
cmake --build build -j
```

HIP build:

```bash
cmake -S . -B build-hip -DPAGEMOLD_BACKEND=HIP -DBUILD_TESTS=ON
cmake --build build-hip -j
```

## Primary UMD API

See `pagemold/include/umd_api.h`.

Key entrypoints:

- VA lifecycle: `MemAddressReserve`, `MemAddressReserveEx`, `MemAddressFree`
- Object lifecycle: `MemCreateWithPFN`, `MemRelease`, `MemHandleClone`
- Mapping: `MemMapAsync`, `MemMapPtePop`, `MemMapPtePop2MBFast`, `MemMapPtePopAsync`
- Unmapping: `MemUnmap`, `MemUnmapAsync`
- User PGT export: `MemExportUserPageTable`

## Legacy API Status

- `pagemold.h` is retained only as transitional surface.
- Old `PageMoldApi` compatibility is intentionally dropped.
- New development and tests should target `umd_api.h` and wrapper APIs.

## LD_PRELOAD Wrappers

Built shared wrappers:

- CUDA: `libpagemold_cuda.so`
- HIP: `libpagemold_hip.so`

Example:

```bash
LD_PRELOAD=./build/pagemold/src/backend/nv/libpagemold_cuda.so <your_program>
```

Installed usage (after `cmake --install build`):

```bash
LD_PRELOAD=/usr/local/lib/libpagemold_cuda.so.1 <your_program>
```

## Install and CMake Package

PageMold installs headers, libraries, and exports `PageMoldTargets` + `PageMoldConfig.cmake`.

Consumer usage:

```cmake
find_package(PageMold REQUIRED)
target_link_libraries(your_target PRIVATE PageMold::umd)
```

## Tests

NVIDIA tests are split by semantics:

- `tests/umd/nvidia/core`
- `tests/umd/nvidia/async`
- `tests/umd/nvidia/wrapper`
- `tests/umd/nvidia/diag`

Quick run:

```bash
ctest --test-dir build -L 'nv'
ctest --test-dir build -R 'test_nv_osdi_'
```

Detailed runbook: `tests/umd/nvidia/README.md`

AMD quick acceptance:

```bash
cd build
./tests/umd/amd/test_amd_umd_export_user_pgt
./tests/umd/amd/test_amd_umd_map_2mb_fast
./tests/umd/amd/test_amd_umd_map_multi_2mb
./tests/umd/amd/test_amd_umd_map_contig_raw
./tests/umd/amd/test_amd_umd_tlb_flush
```

Optional AMD diagnostic probe:

```bash
cd build
PAGEMOLD_TEST_PROBE_LEAF_LEVEL3=1 PAGEMOLD_TEST_MAX_PAGES=8 ./tests/umd/amd/test_amd_umd_map_multi_2mb
```

## Benchmarks

See `benchmarks/README.md`.

## Design Mapping and Refactor Baseline

- Paper-to-implementation mapping: `docs/umd_mapping.md`
- Legacy migration guide: `docs/migration_legacy_to_umd.md`
- Extracted paper notes: `docs/all.txt`
- Logging policy: `docs/logging_policy.md`
- Regression checklist: `docs/regression_checklist.md`
- Commit split guide: `docs/commit_split_plan.md`
