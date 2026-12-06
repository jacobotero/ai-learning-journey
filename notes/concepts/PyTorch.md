# PyTorch

**Phase 0.0** · Related: [[Tensors]] · [[GPUs and CUDA]] · [[Autograd]] · [[TensorFlow and Keras]]

## The one-sentence version
PyTorch is a Python library for building and training neural networks. Meta made it, and it's the most widely used tool in AI research and industry.

## Its three main jobs
1. **[[Tensors]]**: a data type for big grids of numbers (like NumPy arrays), plus fast math on them. Neural networks are mostly giant tables of numbers being multiplied.
2. **Running on the GPU**: the same tensor math, done on thousands of GPU cores through [[GPUs and CUDA|CUDA]].
3. **[[Autograd]]**: automatically computes the [[Derivatives]] of the loss with respect to every weight, so [[Gradient Descent]] knows which way to nudge each one. In Phase 0.2 I build my own tiny version of this, so I know exactly what PyTorch does under the hood.

## Why PyTorch (vs. TensorFlow)
- Code runs line by line like normal Python ("eager"), so it's easy to debug with prints and breakpoints.
- Dominant in research and most of industry; most open models (Llama, Qwen, etc.) are PyTorch.
- [[TensorFlow and Keras]] is Google's alternative. I'll do one side quest in it to compare.

## My setup
- Version `2.15.0+cu132` in the project's `.venv`, pinned in `requirements.txt`
- `torchvision` installed alongside it (image datasets like MNIST, used in Phase 0.4)

## Project rule
In Phase 1 I use PyTorch tensors + autograd but **write every layer myself** (attention, layernorm, etc.). No `nn.Transformer` / `nn.MultiheadAttention`.

## In my own words
<!-- one sentence, written by me -->
