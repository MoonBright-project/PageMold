# PyTorch Integration Workspace

This directory holds the PageMold-to-PyTorch integration layer.

Scope:
- keep PyTorch-specific bridge code out of `pagemold/src`
- keep experimental patches and scripts out of the core runtime
- stage the async allocator integration against PyTorch 2.7.0

Current direction:
- target PyTorch's async allocator path, not a standalone demo allocator
- use PageMold runtime-compatible pointers for PyTorch-facing allocations
- keep raw OSDI pointer mode out of the PyTorch integration path

Layout:
- `allocator/`: bridge library and public integration headers
- `patches/`: small PyTorch-side patches
- `scripts/`: build and test helpers
- `tests/`: focused smoke tests for the bridge layer

Notes:
- this workspace is intentionally separate from the main PageMold build graph
- PyTorch source should live in a sibling repo, for example
  `/home/zhangyangyu/moonbright_workspace/pytorch`
- allocator debugging notes for the runtime-compatible small-pool path live in
  `workspace_expand/pytorch/DEBUG_small_pool.md`

## OSDI v1

Current `osdi-v1-smallpool` status:

- `backend:pagemoldAsync` is wired into the PyTorch 2.7.0 branch
- runtime-compatible allocations use the PageMold async allocator
- small requests are handled by the runtime-compatible small-pool path
- large requests remain page-granular

Validated PyTorch tests on GPU:

- `test/test_pagemold_async_smoke.py`
- `test/test_pagemold_async_stress.py`
- `test/test_pagemold_async_fragmentation.py`
- `test/test_pagemold_async_workload.py`

Recommended validation commands:

```bash
export PYTHONPATH=/home/zhangyangyu/moonbright_workspace/pytorch:/home/zhangyangyu/moonbright_workspace/pytorch/build/lib.linux-x86_64-cpython-311
export LD_LIBRARY_PATH=/home/zhangyangyu/moonbright_workspace/pytorch/build/lib:/home/zhangyangyu/moonbright_workspace/PageMold/build/workspace_expand/pytorch/allocator:$LD_LIBRARY_PATH
export PAGEMOLD_ROOT=/home/zhangyangyu/moonbright_workspace/PageMold
export PYTORCH_CUDA_ALLOC_CONF=backend:pagemoldAsync
CUDA_VISIBLE_DEVICES=1 /home/zhangyangyu/anaconda3/envs/moonbright_torch/bin/python /home/zhangyangyu/moonbright_workspace/pytorch/test/test_pagemold_async_smoke.py
CUDA_VISIBLE_DEVICES=1 /home/zhangyangyu/anaconda3/envs/moonbright_torch/bin/python /home/zhangyangyu/moonbright_workspace/pytorch/test/test_pagemold_async_workload.py
```

Allocator configuration notes:

- primary small-pool env: `PAGEMOLD_ASYNC_SMALL_POOL_MAX_BYTES`
- runtime-compatible small-pool is enabled by default in the current mainline

Known boundary:

- this path targets PyTorch/runtime-compatible usage
- raw-mode experiments and benchmark-only fast paths should stay out of this
  integration layer
