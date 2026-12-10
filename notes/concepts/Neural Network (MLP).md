# Neural Network (MLP)

**Phase 0.3** · Related: [[Vectors and Dot Products]] · [[Activation Functions]] · [[Autograd]] · [[Training Loop]] · [[Loss Function]] · Code: `phase0/autograd/nn.py`

## The one-sentence version
An **MLP** (multi-layer perceptron) is layers of neurons in a chain: each neuron computes `tanh(w · x + b)`, a layer runs many neurons on the same input, and each layer's outputs become the next layer's inputs.

## The big picture
```
engine.py  →  one number that remembers its history (Value)       ← 0.2
nn.py      →  arranges many Values into a network                 ← 0.3
training   →  uses the gradients to tune those Values             ← 0.3
```
`nn.py` adds **no new math**. Everything is still `*`, `+` and `tanh` on Values, which the engine already knows how to differentiate. The classes are **organization**, so I can say "build a 3 → 4 → 4 → 1 network" in one line.

```
MLP        a list of Layers, run one after another
 └ Layer      a list of Neurons, all reading the same input
    └ Neuron     a list of weights + a bias: tanh(w·x + b)
       └ Value      one number with a .grad
```

## Neuron
```python
class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for i in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        total = 0
        for wi, xi in zip(self.w, x):
            total += wi * xi
        total += self.b              # once, AFTER the loop
        return total.tanh()
```
- **`nin`** = number of inputs = number of weights. It's handed in by `Neuron(3)`; don't overwrite it.
- **Random init:** if every weight started identical, every neuron would get identical gradients and stay clones forever. Randomness breaks the symmetry.
- **Bias:** shifts the threshold, so the neuron can fire even when inputs are small (or need lots of evidence). It's like a weight whose input is always 1.
- **Everything learnable must be a `Value`**, or it has no `.grad` and can't learn.

## Layer
```python
class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for i in range(nout)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]
```
`Layer(3, 4)` = 4 neurons, each with 3 weights. All get the **same** `x` but start with different random weights, so they learn different patterns. A layer turns one list of numbers into another list.

## MLP
```python
class MLP:
    def __init__(self, nin, nouts):
        sizes = [nin] + nouts          # MLP(3, [4, 4, 1]) → [3, 4, 4, 1]
        self.layers = [Layer(sizes[i], sizes[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)               # each layer's output feeds the next
        return x
```
Neighboring pairs in `sizes` guarantee each layer expects exactly as many inputs as the previous one produces: `Layer(3,4)`, `Layer(4,4)`, `Layer(4,1)`.

`x = layer(x)`: the right side runs first with the **old** `x`, then the result replaces it. `x` changes size as it flows: 3 → 4 → 4 → 1.

## parameters(): collecting every knob
Each class returns a **flat list** of all its Values, asking only the level directly below it (**delegation**):
```
Neuron: self.w + [self.b]                           → 4
Layer:  every neuron's parameters joined with +=    → 16, 20, 5
MLP:    every layer's parameters joined with +=     → 41
```
- **`+=` vs `.append`:** `+=` pours the items in (flat). `append` adds the whole list as one item, giving a list of lists.
- The list holds the **real** Value objects, not copies, so `p.data -= ...` changes the actual network. That's what makes the training step work.
- PyTorch has the same thing: `model.parameters()`.

## Python tools I learned
- **List comprehension:** `[WHAT EACH ITEM IS for i in range(HOW MANY)]`. The `for` part *creates* the loop variable (`n` in `[n(x) for n in self.neurons]`). An unused loop variable is often written `_`.
- **`__call__`:** lets you call an object like a function: `neuron(x)` runs `neuron.__call__(x)`.
- **`( )` vs `[ ]`:** `thing(x)` **calls** it (`__call__`); `thing[x]` **indexes** it (`__getitem__`). "Not subscriptable" means I used `[ ]` on something that only supports `( )`.
- **`Value` vs `Value(2.0)`:** `Value` alone is the **class** (the blueprint); calling it makes an **object**.
- **`random.uniform(a, b)`:** a random float between a and b. `random.seed(42)` makes the sequence repeat, for reproducible runs.

## Checks I ran
- `Neuron(3)` on `[1, 2, 3]` → one Value in (−1, 1), different each run.
- **Gradient check** with a fixed seed: output 0.642, weight grads **[0.588, 1.175, 1.763]** (ratio exactly 1 : 2 : 3 = the inputs × the tanh slope `1 − 0.642²` = 0.588), bias grad **0.588** (slope × 1). If the bias were missing, its grad would be 0; if added 3 times, it would be 3 × the slope.
- `Layer(3, 4)` → 4 Values. `MLP(3, [4, 4, 1])` → a list with 1 Value.
- `len(mlp.parameters())` → **41** (16 + 20 + 5), matching the hand count.

## Mistakes I made
- `self.w = w` (no `w` existed) and `nin = random.uniform(-1, 1)` (overwrote the count with a random decimal).
- `if __name__ == "__main__":` indented inside the class.
- `[Value * Value ...]` (multiplying the class by itself), then `[b * b ...]`: the item doesn't need any multiplication, it's just `Value(random number)`.
- Bias as a plain float: it works forward but has no `.grad`, so it would never learn.
- Forgot to add the bias at all. The output still *looked* fine, which is why the `b.grad == 0` check matters.
- Added the bias **inside** the loop, so it counted 3 times. The output was **−0.9999**, a **saturated** tanh: slope ≈ 0, so almost no learning.
- `n[x]` and `l[1.0, 2.0, 3.0]` → "not subscriptable" (used `[ ]` instead of `( )`).
- `layer(1.0, 2.0, 3.0)` → "takes 2 positional arguments but 4 were given": 3 separate arguments instead of one list. You need both: `layer([1.0, 2.0, 3.0])`.
- `[[nin] + [nouts]]` → `[[3, [4, 4, 1]]]`: `nouts` is already a list, and the outer brackets added another layer.
- `range(nouts)` → `range` needs a number, so use `len(nouts)`.

## In my own words
<!-- one sentence, written by me -->
