# Computation Graph

**Phase 0.2** · Related: [[Autograd]] · [[Backpropagation]] · [[PyTorch]]

## The one-sentence version
Every calculation becomes a **graph**: each number is a node, with edges pointing back to the numbers it was made from. The backward pass walks this graph from the end to the start.

## Example
For `c = a * b + Value(1.0)` with a = 2, b = 3:
```
a (2.0) ──┐
          ├──[*]──► (6.0) ──┐
b (3.0) ──┘                 ├──[+]──► c (7.0)
                   (1.0) ───┘
```
In my `Value` class, each node stores its parents in `_prev` and the operation in `_op`:
```python
c._prev            # (Value(data=6.0), Value(data=1.0))
c._prev[0]._prev   # (Value(data=2.0), Value(data=3.0)): walked two steps back
```

## Key facts
- It's a **DAG** (directed acyclic graph): edges have a direction, and there are no cycles (a value can't be made from itself).
- `_prev` must hold the parent **objects** (`(self, other)`), not their numbers. Otherwise you can't keep walking back, and the backward pass can't write into the parents' grads.
- **Parents, not grandparents:** when `a + b` makes `c`, c's parents are `a` and `b` themselves, not `a._prev`.
- PyTorch builds one of these graphs behind the scenes every time you do math on tensors that need gradients.

## Coming next
To run the backward pass automatically, every node must be processed **after** everything that uses it. Finding that order in a DAG is a classic CS algorithm: **topological sort**.

## In my own words
<!-- one sentence, written by me -->
