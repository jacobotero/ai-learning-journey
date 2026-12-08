# Autograd

**Phase 0.2 (in progress)** · Related: [[Backpropagation]] · [[Chain Rule]] · [[Computation Graph]] · [[Gradient Descent]] · [[PyTorch]] · Code: `phase0/autograd/engine.py`

## The one-sentence version
Autograd = software that **automatically computes the gradient of every number** in a calculation by recording how each number was made (forward) and then applying the [[Chain Rule]] backward. I'm building my own; PyTorch's autograd does the same thing at scale.

## Big picture: where it fits
```
the training loop
  1. FORWARD:  inputs + weights → (+, *, ...) → loss
  2. BACKWARD: walk back from the loss → every weight gets its .grad   ← autograd
  3. UPDATE:   weight = weight − (small number) × grad   (gradient descent)
  repeat
```
My `Value` class handles steps 1 and 2. Step 3 comes in 0.3 when I build neurons.

## What each piece of `Value` is for
```python
def __init__(self, data, _prev=(), _op=''):
    self.data = data                 # the number itself
    self._prev = _prev               # the Values this one was made from (its parents)
    self._op = _op                   # which operation made it: '+', '*', '' (debugging)
    self.grad = 0.0                  # how fast the final answer changes if this number is nudged
    self._backward = lambda: None    # instructions for passing grad back to the parents
```
| Piece | Used in | Why |
|---|---|---|
| `data` | forward | the actual number |
| `_prev` | backward | to walk *back* through the chain |
| `_op` | debugging | see how a value was made |
| `grad` | backward | the answer we're after: this number's slope |
| `_backward` | backward | the operation's local slope rule, saved for later ("sticky note") |

## The local slope rules
Every rule has the same shape: **`input.grad += (local slope) × out.grad`**

| Operation | `self.grad +=` | `other.grad +=` |
|---|---|---|
| `out = a + b` | `1 * out.grad` | `1 * out.grad` |
| `out = a * b` | `other.data * out.grad` | `self.data * out.grad` |

- **`+`**: nudge a by 0.001 and out changes by 0.001, so the slope is **1**. Addition passes the grad straight through.
- **`*`**: nudge a and out changes **b times** as much, so the slope with respect to one input is **the other input's value**. Picture: area of a rectangle `a` wide and `b` tall; widen it a sliver and the new area is a strip of height `b`.
- **Always `+=`, never `=` or `*=`.** A value used more than once (like `b * b`) gets a contribution from each path, and they **add up**. `=` would overwrite; `*=` on a grad starting at 0 stays 0.

### Why store `_backward` as a function?
During the forward pass, `out.grad` isn't known yet. It only becomes known once the backward pass reaches `out` from the end. So each operation saves **instructions for later** as a closure (a function defined inside `__add__`/`__mul__` that remembers `self`, `other`, `out`).

## Full trace of my test
```python
x = Value(2.0)
a = x * Value(3.0)     # 6.0
b = a + Value(5.0)     # 11.0
L = b * b              # 121.0
```
```
x (2.0) ───┐
           ├─[*]─► a (6.0) ──┐
3.0 ───────┘                 ├─[+]─► b (11.0) ══╗
                    5.0 ─────┘                  ╠═[*]═► L (121.0)
```
**Backward, by hand:**
| Call | Rule | Result |
|---|---|---|
| `L.grad = 1.0` | dL/dL = 1, every backward pass starts here | L.grad = 1 |
| `L._backward()` (b * b) | `*` rule, b is both self and other | b.grad = 11×1 + 11×1 = **22** (= 2b ✓) |
| `b._backward()` (a + 5) | `+` rule, passes straight through | a.grad = 22, five.grad = 22 |
| `a._backward()` (x * 3) | `*` rule | x.grad = 3×22 = **66**, three.grad = 2×22 = 44 |

Check by nudging: x = 2.001 → a = 6.003 → b = 11.003 → L ≈ 121.066. L changed by 0.066 = 66 × 0.001 ✓

**Every number got a grad, including the constants 3.0 and 5.0.** In a neural network those would be **weights**. A neuron is basically `out = w * x + b`, the same shape as my test.

## Mistakes I made (and what they taught me)
- Copied `Point`'s two attributes (`data`, `data2`). A Value holds **one** number; the two numbers in `a + b` come from two different objects (`self` and `other`).
- Stored `self._prev` as the new value's parents. That's the *grandparents*. The parents are `self` and `other` themselves.
- Stored `(self.data, other.data)` (numbers) instead of `(self, other)` (objects): "wrote down my parents' ages instead of who they are." You can't walk back through a number or update its grad.
- `_backward` without `out.grad`, and `*=` in `__mul__`, gave 0.0.
- Used the `*` rule inside `__add__` and **still got 42**, because `other.data` happened to be 1.0. Changing the test to 5.0 exposed it (66 expected). **Lesson: tests can pass by luck; avoid 1 (and 0) as test values.**

## Still to do in 0.2
- `backward()` that finds the right order automatically (I called L → b → a by hand)
- More ops: power, subtraction, division, `tanh` / `relu`
- pytest tests against PyTorch's autograd

## In my own words
<!-- one sentence, written by me -->
