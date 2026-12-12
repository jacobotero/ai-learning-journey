# PyTorch

**Phase 0.0, 0.4** · Related: [[Tensors]] · [[GPUs and CUDA]] · [[Autograd]] · [[Matrix Multiplication]] · [[Cross-Entropy Loss]] · [[TensorFlow and Keras]] · Code: `phase0/07_pytorch.ipynb`, `phase0/08_mnist.ipynb`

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

## Phase 0.4: what I actually used
PyTorch = NumPy-style arrays + my engine's autograd + GPU. Each `@` / `+` / `tanh` records a node (`.grad_fn` ≈ my `_prev`/`_op`); `backward()` walks the graph in reverse like my `backward()`, but each node is a **whole matrix**, not one number.

### Everything I built by hand has a PyTorch version
| I built (0.3) | PyTorch | Does |
|---|---|---|
| `Layer` (minus tanh) | `nn.Linear(16, 1)` | W and b with good init, `x @ W + b` |
| `.tanh()` / `.relu()` | `nn.Tanh()` / `nn.ReLU()` | activation as its own layer |
| `MLP` | `nn.Sequential(...)` | runs layers in order (my `x = layer(x)` loop) |
| `mlp.parameters()` | `model.parameters()` | all weights and biases |
| zero-grad loop | `optimizer.zero_grad()` | |
| update loop | `optimizer.step()` | `p -= lr * p.grad` without tracking |

### The standard training loop
```python
model = nn.Sequential(...).to(device)                        # 1. build, 2. move
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)    # 3. THEN the optimizer
loss_fn = nn.CrossEntropyLoss()

for epoch in range(5):
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images.flatten(1))
        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```
Evaluation: `model.eval()` + `with torch.no_grad():` (only measuring, so no graph needed; no optimizer, no backward).

### Things worth remembering
- **`with torch.no_grad():`** for updates by hand and for evaluation. Otherwise PyTorch records every operation.
- **`p -= ...` (in place), not `p = p - ...`**, which makes a new tensor and leaves the real weight unchanged.
- **SGD vs. Adam:** SGD = one learning rate for everything. Adam adapts the step per parameter and usually works out of the box (`lr=1e-3`). It's the default in most deep learning.
- **Saving:** trained weights live only in kernel memory, and a restart erases them. `torch.save(model.state_dict(), "x.pt")` / `model.load_state_dict(torch.load("x.pt"))`. `*.pt` is gitignored.

### Mistakes I made
- **`out.grad = None` instead of zeroing the parameters' grads.** Gradients piled up, the updates grew huge, and every tanh saturated. The clue: losses were **exact multiples of 0.04** (each completely wrong point adds 4/100), and accuracy got *worse* after step 100. This is the zero-grad blind spot from my PR #3 review, showing up for real.
- **Created the optimizer, then rebuilt the model.** The optimizer kept updating the *old* model's tensors, so the new model stayed at 2.3 (guessing) for 5 epochs. **Create the optimizer after the model is final.**
- A failed first `import torch` → "can only be initialized once per process". **Restart the kernel** (`In[4]` showed it hadn't restarted). The first failure was probably low memory.
- `NameError` for `X` / `loss_fn` after a restart: the cell that creates them hadn't run. **Make important cells self-contained.**

## Project rule
In Phase 1 I use PyTorch tensors + autograd but **write every layer myself** (attention, layernorm, etc.). No `nn.Transformer` / `nn.MultiheadAttention`.

## In my own words
<!-- one sentence, written by me -->
