Keep PyTorch-side patches small and reviewable.

Guideline:
- prefer one logical patch per file
- keep PageMold implementation code out of the PyTorch repo
- only patch the minimum hooks needed to route PyTorch async allocation
