# PyTorch Small-Pool Debug Notes

This note records the runtime-compatible small-pool investigation that led to
the current `core/allocator` design. The goal is to preserve the reasoning and
the failure signatures so future allocator changes do not repeat the same
mistakes.

## Scope

This document is only about the PyTorch-facing, runtime-compatible path:

- `backend:pagemoldAsync`
- `workspace_expand/pytorch/allocator`
- `pagemold/src/core/allocator`

It is not a note about raw-mode experiments or benchmark-only fast paths.

## Final Conclusion

The small-pool path is viable in the runtime-compatible mode, but only if the
allocator obeys three rules:

1. Use a block-pool model, not the old slot-based slab model.
2. Round internal small blocks to a minimum allocator granularity (`512B`).
3. Never merge or recycle a block while a neighboring block is still in
   `pending_reuse`.

The failure was not a fundamental incompatibility between PyTorch and PageMold.
It was a bug in the small-pool block lifecycle.

## What Failed

The original runtime-compatible small-pool experiments exposed several failure
signatures:

- `FAULT_INFO_TYPE_UNSUPPORTED_KIND`
- `launch host callback failed: misaligned address`
- PyTorch assertion:
  `address returned by PageMold already exists in ptr_info`

The most useful signal was the duplicate `ptr_info` insertion. That proved the
allocator reused a live small-pool address too early.

## Root Cause

The bug was in the small-pool state machine.

Old behavior:

- a small block was freed
- it entered `pending_reuse`
- `DrainPending()` merged it with adjacent free blocks
- the merge logic did not exclude adjacent blocks that were also still pending
- a later allocation could receive an address that PyTorch still considered live

That is why PyTorch reported duplicate addresses and why training workloads were
unstable even when simple PageMold unit tests passed.

## Fixes That Mattered

### 1. Replace slot-based slab with block-pool model

New objects:

- `Segment`
- `Block`
- `SmallBlockPool`

Files:

- `pagemold/src/core/allocator/block_pool.h`
- `pagemold/src/core/allocator/block_pool.cc`

### 2. Enforce minimum allocator granularity

Small requests are allowed to be arbitrarily small at the API level, but the
allocator must not create arbitrarily small internal blocks.

Current rule:

- minimum internal small-block size = `512B`

This matches the basic expectation of modern GPU allocators and avoids invalid
states such as `req=1 size=1`.

### 3. Do not merge with pending neighbors

This was the critical correctness fix.

When draining pending frees:

- a block may merge with a free neighbor only if that neighbor is:
  - not allocated
  - not pending reuse

Without this rule, the allocator can reintroduce a live address into the free
pool too early.

### 4. Propagate `recordStream` into allocator core

PyTorch-side bookkeeping is not enough. The allocator must know about recorded
usage streams so free ordering is enforced at the allocator level.

Files:

- `pagemold/src/core/runtime.h`
- `pagemold/src/core/malloc_async.cc`
- `pagemold/src/core/allocator/allocator_core.h`
- `pagemold/src/core/allocator/allocator_core.cc`
- `workspace_expand/pytorch/allocator/include/pagemold_torch_allocator.h`
- `workspace_expand/pytorch/allocator/src/pagemold_torch_allocator.cc`
- PyTorch patch:
  - `c10/cuda/CUDAPageMoldAsyncAllocator.cpp`

## Tests That Were Useful

PageMold focused tests:

- `test_nv_osdi_async_runtime_compat_small_pool_record_stream`
- `test_nv_osdi_async_runtime_compat_multi_page`
- `test_nv_osdi_async_runtime_compat_compute_chain`
- `test_nv_osdi_async_runtime_compat_mixed_compute`
- `test_nv_osdi_async_runtime_compat_copy_reduce`
- `test_nv_osdi_async_runtime_compat_cublas_gemm`

PyTorch tests:

- `test_pagemold_async_smoke.py`
- `test_pagemold_async_stress.py`
- `test_pagemold_async_fragmentation.py`
- `test_pagemold_async_workload.py`

Focused PyTorch cases that were especially useful:

- `test_layernorm_backward_only`
- `test_linear_stack_backward_only`

## Commands That Closed the Loop

Build:

```bash
cmake --build /home/zhangyangyu/moonbright_workspace/PageMold/build --target pagemold_torch_allocator -j4
export PAGEMOLD_ROOT=/home/zhangyangyu/moonbright_workspace/PageMold
cd /home/zhangyangyu/moonbright_workspace/pytorch
cmake --build build --target c10_cuda -j4
```

Focused PyTorch validation on GPU 1:

```bash
export PYTHONPATH=/home/zhangyangyu/moonbright_workspace/pytorch:/home/zhangyangyu/moonbright_workspace/pytorch/build/lib.linux-x86_64-cpython-311
export LD_LIBRARY_PATH=/home/zhangyangyu/moonbright_workspace/pytorch/build/lib:/home/zhangyangyu/moonbright_workspace/PageMold/build/workspace_expand/pytorch/allocator:$LD_LIBRARY_PATH
export PAGEMOLD_ROOT=/home/zhangyangyu/moonbright_workspace/PageMold
export PYTORCH_CUDA_ALLOC_CONF=backend:pagemoldAsync
CUDA_VISIBLE_DEVICES=1 /home/zhangyangyu/anaconda3/envs/moonbright_torch/bin/python /home/zhangyangyu/moonbright_workspace/pytorch/test/test_pagemold_async_workload.py
```

Focused PageMold validation on GPU 1:

```bash
CUDA_VISIBLE_DEVICES=1 ctest --test-dir /home/zhangyangyu/moonbright_workspace/PageMold/build -V -R test_nv_osdi_async_runtime_compat_small_pool_record_stream
```

## Design Rule Going Forward

For the PyTorch/runtime-compatible path:

- keep the allocator semantics in `core/allocator`
- treat small-pool as a block allocator, not a page-slot allocator
- treat `recordStream` as allocator state, not just framework state
- do not add benchmark-only fast paths into this mainline path

If an optimization cannot preserve these rules, it belongs in `custom/` or an
explicit experimental path, not in the main allocator.
