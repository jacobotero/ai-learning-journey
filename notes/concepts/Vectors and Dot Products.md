# Vectors and Dot Products

**Phase 0.3** · Related: [[Neural Network (MLP)]] · [[Autograd]] · [[Gradient Descent]] · Leads to: [[Matrix Multiplication]] · [[Self-Attention (Q, K, V)]] · [[RAG]] · Code: `phase0/03_dot_product.ipynb`

## The one-sentence version
A **vector** is a list of numbers. The **dot product** of two vectors multiplies them pair by pair and adds up the results, giving one number that measures **how much the two vectors point the same way**.

## The computation
```
a = [1, 2, 3]
b = [4, 5, 6]
a · b = 1·4 + 2·5 + 3·6 = 32
```
My `dot` function:
```python
def dot(a, b):
    total = 0
    for ai, bi in zip(a, b):   # zip pairs them up: (1,4), (2,5), (3,6)
        total += ai * bi
    return total
```

## What the number means (geometry)
| My test | Result | Meaning |
|---|---|---|
| same direction | **4** (positive) | the vectors agree |
| opposite directions | **−2** (negative) | the vectors disagree |
| right angle | **0** | the vectors are unrelated |

The sign tells you alignment. The size grows with both alignment and how long the vectors are.

## Why this matters for AI: a neuron is a pattern detector
A neuron computes `w · x + b`. The weights `w` are a **pattern**, and the dot product asks **"how much does this input look like my pattern?"**: big positive if it matches, negative if it's the opposite, near 0 if unrelated.

The same operation shows up again later:
- **Attention (Phase 1):** "how relevant is this word to that word?" is a dot product of two vectors.
- **RAG (Phase 2):** "how similar is this document to the question?" is a dot product of two embedding vectors.

## The gradient fact: each weight's grad equals its input
I ran `dot` on Values: `w = [2, 3, 5]`, `x = [5, 7, 2]` → **41**, with grads **[5, 7, 2]**, exactly `x`.

This follows from the `*` rule: in `wi * xi`, the slope with respect to `wi` is the **other side**, `xi`.

Consequences:
1. **Big inputs mean big updates.** An input of 1000 gives its weight a gradient 1000 times bigger than an input of 1 does. That's why inputs get **normalized** to similar ranges before training.
2. **An input of 0 means no learning** for that weight on that example.
3. Training slowly reshapes each neuron's weight vector toward the inputs it should respond to.

## Mistakes I made
- My first `dot` used the hard-coded demo lists instead of its parameters `a` and `b`.
- It **printed** the answer instead of **returning** it, so nothing calling it could use the result.
- Printing Values inside the loop created extra new Values instead of just showing them.

## In my own words
<!-- one sentence, written by me -->
