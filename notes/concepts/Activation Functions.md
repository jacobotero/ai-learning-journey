# Activation Functions

**Phase 0.2** · Related: [[Neural Network (MLP)]] · [[Autograd]] · [[Gradient Descent]] · Code: `relu()` and `tanh()` in `phase0/autograd/engine.py`

## The one-sentence version
A simple **non-linear** function applied after each neuron's weighted sum, so that stacking layers actually adds power instead of collapsing into one straight line.

## Why networks need them
A neuron's weighted sum (`w1·x1 + w2·x2 + b`) is a straight line. Stacking straight lines gives... a straight line:
```
layer 1:  y = 2x + 1
layer 2:  z = 3y − 4
together: z = 6x − 1      ← still one straight line
```
100 purely linear layers = no smarter than 1. Put a **bend** (activation) between layers and the network can approximate almost any shape.

## ReLU (rectified linear unit): most common in modern networks
```
relu(x) = max(0, x)

      out │      /
          │    /
   ───────┼──/──────── x
```
- Slope: **1** if x > 0, **0** if x ≤ 0
- Cheap and simple
- ⚠️ **Dying ReLU:** if a neuron's inputs keep landing in the flat region, its slope is 0, so `w −= lr × 0` never changes and it **stops learning permanently**. Fixes: **Leaky ReLU** (small slope for negatives), careful initialization.

## tanh: S-curve that squashes into (−1, 1)
```
      out │        ______  1
   ───────┼────/───────── x
   −1 ────┼‾‾
```
- Slope: **`1 − t²`** where `t = tanh(x)`. Written in terms of the *output*, so I store `t` and reuse it in `_backward`.
- Steep near 0, nearly flat at the edges. The flat edges give tiny slopes and slow learning (a milder version of the dying-ReLU issue).

## My implementation
Both follow the single-input template (same as `__pow__`):
```python
def relu(self):
    out = Value(max(self.data, 0), (self,), 'ReLU')    # 1. build result FIRST
    def _backward():                                   # 2. sticky note = a function
        self.grad += (1 if out.data > 0 else 0) * out.grad
    out._backward = _backward                          # 3. attach to OUT
    return out                                         # 4. return it
```

## Checks I ran
| Test | Result |
|---|---|
| relu(3.0) | 3.0, grad 1 |
| relu(−2.0) | 0, grad 0 |
| tanh(0.5) | 0.4621, grad 0.7864 |
| nudge check `slope(math.tanh, 0.5, 1e-6)` | ≈ 0.7864 ✓, my first **gradient check** |

## Mistakes I made
- First `relu` overwrote `self.data` (never change the input; build a new Value), used `out` before creating it (`UnboundLocalError`: Python runs top to bottom), set `_backward = 1` (a number, not a function), and had no `return`.
- Missing comma: `max(...)(self,)` gives **`'float' object is not callable`**. When you see "X is not callable," look for a missing comma before a `(`.
- tanh's data set to the slope formula `1 − t²` (data should be `t`; the slope goes only in `_backward`).
- Forgot `* out.grad` in tanh. Passed the simple test by luck (out.grad = 1); would break inside a chain.

## In my own words
<!-- one sentence, written by me -->
