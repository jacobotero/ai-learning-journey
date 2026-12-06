# GPUs and CUDA

**Phase 0.0** · Related: [[PyTorch]] · [[Tensors]] · [[Floating-Point Precision]]

## The one-sentence version
Neural networks are mostly huge numbers of simple multiplications, and a **GPU** does thousands of them at once. **CUDA** is NVIDIA's software that lets programs like [[PyTorch]] use the GPU.

## CPU vs. GPU
| | CPU | GPU |
|---|---|---|
| Cores | A handful of powerful cores | Thousands of small, simple cores |
| Good at | Complex tasks, one after another | The same simple math on lots of numbers in parallel |
| For training | Slow | 10-100x faster |

## My setup
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU, **4 GB VRAM** (the GPU's own memory)
- **Driver:** 617.14, supports CUDA up to 13.4 (shown by `nvidia-smi`)
- **PyTorch build:** `2.15.0+cu132`, the CUDA 13.2 build (PyTorch's recommended default)
- Check it works:
  ```python
  import torch
  torch.cuda.is_available()      # True
  torch.cuda.get_device_name(0)  # 'NVIDIA GeForce RTX 3050 Laptop GPU'
  ```

## Gotchas I learned
- On Windows, plain `pip install torch` gives the **CPU-only** build. You need PyTorch's `--index-url` from pytorch.org to get the CUDA build. Check that the version ends in `+cu...`, not `+cpu`.
- Pick PyTorch's **recommended (highlighted) CUDA version**, not just the newest: other libraries are tested against the default.
- **VRAM is the limit** on model size. 4 GB is enough for everything from scratch in Phases 0-1 (with tricks like 16-bit floats). Fine-tuning real LLMs in Phase 2 needs free Colab/Kaggle GPUs or cheap rentals.

## In my own words
<!-- one sentence, written by me -->
