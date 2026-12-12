# Matrix Multiplication

**Phase 0.4** · Related: [[Vectors and Dot Products]] · [[Neural Network (MLP)]] · [[Tensors]] · [[PyTorch]] · Code: `phase0/06_numpy.ipynb`

## The one-sentence version
A matrix multiply (`@`) is **many dot products at once**, so a whole layer of neurons, run on a whole batch of inputs, becomes **one line**.

## A layer is a matrix
Stack each neuron's weights as a **column**:
```
            neuron1 neuron2 neuron3 neuron4
weight 1  [  w11     w12     w13     w14  ]
weight 2  [  w21     w22     w23     w24  ]      W.shape = (3, 4)
weight 3  [  w31     w32     w33     w34  ]
```
`x @ W` = one dot product per column = every neuron's weighted sum. So my whole `Layer(3, 4)` is:
```python
np.tanh(x @ W + bias)
```

## A batch is a matrix too
Stack the inputs as **rows** (one example per row):
```
(4, 3) @ (3, 4) → (4, 4)
examples ┘   └ neurons
```
Row i of the result = the layer's output for example i. 16 dot products, one call. I checked that row 0 of the batched result equals running example 0 alone ✓.

## The shape rule
For `A @ B`: the **inner** numbers must match; the result takes the **outer** ones.
```
(3,)   @ (3, 4)  → (4,)
(100, 2) @ (2, 16) → (100, 16)
```
**Shape mismatches are the #1 error in deep learning code.** Weight matrix for any layer = `(inputs, neurons)`; bias size = `neurons`.

## Broadcasting
`X @ W` is `(4, 4)` but `bias` is `(4,)`. NumPy/PyTorch **stretch** the smaller one to fit, so the bias is added to **every row**. Each example gets the same bias per neuron, which is exactly right.

## NumPy basics I learned
- Math on arrays applies to **every element**: `np.array([1, 2, 3]) * 2` → `[2, 4, 6]`
- On **lists**, the same symbols mean something else: `[1, 2, 3] * 2` → `[1, 2, 3, 1, 2, 3]` (repeat), `+` = join. Each type decides what its operators mean (like my `Value.__add__`).
- Dot product: `(a * b).sum()` or `a @ b` → 32
- `.shape`, `np.random.uniform(-1, 1, size=(3, 4))`, `np.tanh`

## Why it's so much faster: ~920×
Same `MLP(2, [16, 16, 1])` forward pass on 100 moon points (`%timeit`):
| | Time |
|---|---|
| NumPy | **47.8 µs** |
| My engine | **44.1 ms** |

My engine makes a Python object for every multiply and add (~10,000 per pass), each handled one at a time. NumPy hands `X @ W` to optimized C that loops over raw numbers packed side by side. A GPU goes further: thousands of cores in parallel.

**The catch:** NumPy has no autograd. Backprop would mean hand-deriving matrix gradients (e.g. grad of `X @ W` w.r.t. `W` = `Xᵀ @ grad`), which is why I moved to [[PyTorch]]. (Doing it by hand in NumPy is an optional side quest.)

## Mistakes I made
- `a @ b` on plain **lists** → `unsupported operand type(s) for @: 'list' and 'list'`. Make them arrays first.
- `sum(np.array(a * np.array(b)))` worked by accident (NumPy quietly converted the list); `(a * b).sum()` is the clean version.
- Forgot `np.tanh` at first. Values of 2.63 and −2.04 were the raw sums, not neuron outputs.
- Reused the name `b` for the bias, which overwrote my `b = [4, 5, 6]`.

## In my own words
<!-- one sentence, written by me -->
