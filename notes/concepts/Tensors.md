# Tensors

**Phase 0.4** · Related: [[PyTorch]] · [[Matrix Multiplication]] · [[GPUs and CUDA]] · [[Autograd]] · Code: `phase0/07_pytorch.ipynb`, `phase0/08_mnist.ipynb`

## The one-sentence version
A **tensor** is PyTorch's grid of numbers: like a NumPy array, but it can live on the GPU and can track gradients like my `Value`.

## Dimensions, by example
| Tensor | Shape | Meaning |
|---|---|---|
| one number | `()` | a scalar (a loss) |
| one moon point | `(2,)` | a vector |
| all moon points | `(100, 2)` | a matrix: 100 rows of 2 |
| one MNIST image | `(1, 28, 28)` | channels × height × width |
| a batch of MNIST | `(64, 1, 28, 28)` | batch × channels × height × width |
| flattened batch | `(64, 784)` | ready for `nn.Linear` |
| model output | `(64, 10)` | 10 scores per image |

**Channels:** grayscale = 1, color (RGB) = 3. PyTorch always keeps the channel dimension, so the same code handles both. That's why I needed `.squeeze()` to plot one image.

## NumPy → PyTorch
| NumPy | PyTorch |
|---|---|
| `np.array(xs)` | `torch.tensor(xs)` |
| `np.random.uniform(-1, 1, size=(2, 16))` | `torch.rand(2, 16) * 2 - 1` |
| `X @ W1` | `X @ W1` |
| `np.tanh(...)` | `torch.tanh(...)` |
| `.sum()`, `.mean()`, `.shape` | same |

## What NumPy arrays can't do
1. **Track gradients:** `.requires_grad_()` makes a tensor a node in the graph (like making a `Value`). After `loss.backward()`, `W1.grad` has the **same shape as `W1`**: one gradient per weight.
2. **Live on the GPU:** `.to(device)` with `device = "cuda"`. **Everything in one operation must be on the same device**, or you get "Expected all tensors to be on the same device".

## Handy operations
- `.squeeze()`: drop size-1 dimensions (`(100, 1)` → `(100,)`)
- `.flatten(1)`: flatten everything after dimension 0 (`(64, 1, 28, 28)` → `(64, 784)`)
- `.argmax(dim=1)`: position of the biggest value in each row (the predicted digit)
- `.item()`: plain Python number out of a one-number tensor
- `.numel()`: number of elements (`sum(p.numel() for p in model.parameters())` = parameter count)
- `(a > 0)` → tensor of True/False; `.float()` → 1.0/0.0; `.mean()` → fraction (one-line accuracy)

## The trailing underscore
Methods ending in `_` change the tensor **in place** (`.requires_grad_()`). Everything else **returns a new tensor**. `images.flatten(1)` on its own line did nothing because I didn't store the result.

## In my own words
<!-- one sentence, written by me -->
