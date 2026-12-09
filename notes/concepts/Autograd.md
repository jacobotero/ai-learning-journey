# Autograd

**Phase 0.2 ✅ (merged in PRs #1 and #2)** · Tests: [[Testing with pytest]] · Related: [[Backpropagation]] · [[Chain Rule]] · [[Computation Graph]] · [[Gradient Descent]] · [[PyTorch]] · Code: `phase0/autograd/engine.py`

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

## The whole engine at a glance (after step 5)
```
FORWARD (automatic as I do math):   x ──[*3]──► 6 ──[+1]──► 7 ──[tanh]──► y
BACKWARD (y.backward()):            topo sort → y.grad = 1 → each node in reverse runs
                                    parent.grad += (local slope) × my.grad
```
| Kind | Operations |
|---|---|
| Own slope rule | `+` (1), `*` (other's value), `**n` (n·x^(n−1)), `relu` (1 or 0), `tanh` (1 − t²) |
| Built from others, no new rule | `-x` = `x * -1`, `a - b` = `a + (-b)`, `a / b` = `a * b**-1` |
| Conveniences | plain numbers on either side via `isinstance` wrapping + `__radd__`, `__rmul__`, `__rsub__`, `__rtruediv__` |

How it'll be used in 0.3:
```python
out = (w1*x1 + w2*x2 + b).tanh()   # a neuron; weights are Values
loss.backward()                    # every weight gets .grad
w.data -= 0.01 * w.grad            # gradient descent
```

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

## `backward()`: doing it automatically (step 4)
```python
def backward(self):
    topo = []
    visited = set()

    def build(node):
        if node not in visited:
            visited.add(node)
            for parent in node._prev:
                build(parent)
            topo.append(node)      # only AFTER all parents are in the list

    build(self)
    self.grad = 1.0
    for v in reversed(topo):
        v._backward()
```

### It returns nothing: it changes objects ("side effects")
- `L.backward()` doesn't hand back an answer. It **writes `.grad` onto every Value object**, like a teacher writing a grade on each student's paper.
- `print(x.grad)` sees the change because the `x` variable and the `x` inside the graph are **the same object** (stored by reference in `a._prev`), not copies.

### Why order matters
A node can only run `_backward()` once its own grad is **complete**, meaning after every node that uses it has run. Calling `a._backward()` before `L` and `b` gave **0.0** (the grad hadn't arrived at `a` yet).

### Topological sort (DFS)
Orders a DAG so every node comes **after its parents**. Reverse it and you get the backward order.
```
build(L)                         L's parents: (b, b)
├─ build(b)                      b's parents: (a, 5.0)
│  ├─ build(a)                   a's parents: (x, 3.0)
│  │  ├─ build(x)    → append x                  [x]
│  │  ├─ build(3.0)  → append 3.0                [x, 3]
│  │  └─ append a                                [x, 3, a]
│  ├─ build(5.0)     → append 5.0                [x, 3, a, 5]
│  └─ append b                                   [x, 3, a, 5, b]
├─ build(b) again    → already visited, skip     ← why `visited` matters
└─ append L                                      [x, 3, a, 5, b, L]
```
Then `reversed(topo)` = L, b, 5, a, 3, x, and each calls its `_backward()`. Leaves (x, 3.0, 5.0) have the do-nothing default `lambda: None`.

### Mistakes I made writing it
- `topo.append(node)` indented **inside** the `for` loop: nodes got added once per parent (doubled grads), and leaves were never added. **In Python, indentation is logic.**
- Defined `build` but never called it. Defining a function doesn't run it.
- `return (self._backward)`: `return` exits on the first loop pass; `self` is always L (use the loop variable `v`); no `()` means it's never called.
- `topo.append(v._backward)` added the sticky notes to the list instead of reading them. Also: don't modify a list while looping over it.
- The fix: `v._backward()`. Name + `()` = call it.

## Step 5: more operations
### Python mechanics
- **Operators are method calls.** `a * b` → `a.__mul__(b)`; even `3 * 4` is `(3).__mul__(4)`. Each type defines its own operators ("dunder" methods).
- **Plain numbers:** `if not isinstance(other, Value): other = Value(other)` at the top of `__add__`/`__mul__`.
- **Numbers on the left (`3 * x`):** Python tries `(3).__mul__(x)` first. int doesn't know Value, so it returns the special signal `NotImplemented`, and Python falls back to `x.__rmul__(3)`. `__rmul__` just flips: `return self * other`.
- **Don't flip subtraction/division:** `__rsub__` is `other - self`, written as `other + (-self)`. Writing `other - self` literally recurses forever (`RecursionError`).
- `__pow__` has **one parent**: `(self,)` (trailing comma = one-item tuple); the exponent is a plain number, enforced with `assert isinstance(other, (int, float))`.

### Building ops from ops
Subtraction and division need **no `_backward`**: they become `+`, `*`, `**` nodes, and the chain rule handles the rest. Example: `b.grad` for `6 / 4` = −0.375 came from the power rule (−1 × 4⁻² = −0.0625) × the `*` rule (6).

### Gradients that surprised me
- `y = 3*x + 1 - x` gives `x.grad = 3 + (−1) = 2`: two paths add up.
- `10 - x` has slope **−1** (x up means result down).
- **Grads accumulate across backward calls** (`+=`), so use fresh Values per test. Real training resets grads to 0 each step.

### Mistakes in step 5
- `other = Value(3)`: hard-coded the number from my test, so it **passed by luck**. Testing with 7 exposed it.
- `other.data` / `other.grad` on a plain-number exponent (`AttributeError: 'int' object has no attribute 'data'`).
- Power rule written with `−` instead of `×`.
- Division used `.data` (returns a plain float, disconnected from the graph), then wrapped a Value in a Value (`Value(data=Value(...))`, no parents, grads 0). The expression *is* the answer: return it directly.

### Reading tracebacks
Read **bottom-up**: last line = what went wrong; lines above = how you got there; `^^^^` = the exact failing piece.

## Mistakes I made (and what they taught me)
- Copied `Point`'s two attributes (`data`, `data2`). A Value holds **one** number; the two numbers in `a + b` come from two different objects (`self` and `other`).
- Stored `self._prev` as the new value's parents. That's the *grandparents*. The parents are `self` and `other` themselves.
- Stored `(self.data, other.data)` (numbers) instead of `(self, other)` (objects): "wrote down my parents' ages instead of who they are." You can't walk back through a number or update its grad.
- `_backward` without `out.grad`, and `*=` in `__mul__`, gave 0.0.
- Used the `*` rule inside `__add__` and **still got 42**, because `other.data` happened to be 1.0. Changing the test to 5.0 exposed it (66 expected). **Lesson: tests can pass by luck; avoid 1 (and 0) as test values.**

## Still to do in 0.2
- ~~`backward()` that finds the right order automatically~~ ✅ step 4
- ~~More ops: power, subtraction, division, `tanh` / `relu`~~ ✅ step 5 (see [[Activation Functions]])
- `if __name__ == "__main__":` guard so test code doesn't run on import
- pytest tests against PyTorch's autograd

## In my own words
<!-- one sentence, written by me -->
