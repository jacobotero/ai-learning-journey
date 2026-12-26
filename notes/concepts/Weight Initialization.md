# Weight Initialization

**Phase 1.2** · Related: [[MLP Language Model]] · [[Activation Functions]] · [[Cross-Entropy Loss]] · Code: `phase1/02_mlp_lm.ipynb`

## The one-sentence version
The random numbers you start from matter: start too big, and the network begins confidently wrong with neurons that can barely learn.

## Problem 1: confidently wrong
My untrained network started at a loss of **26**, but knowing nothing should score −log(1/27) = **3.30**. Each score added up 200 random values, so scores reached ±54, and softmax turned them into near-certainty.

**Fix:** shrink the last layer so all scores start near 0.
```python
W2 = torch.randn((hidden, 27), generator=g) * 0.01
b2 = torch.randn(27, generator=g) * 0
```

## Problem 2: stuck tanh neurons
Big inputs push `tanh` to almost exactly ±1, where the curve is flat and the gradient is near 0. **62%** of my hidden values started out stuck. After the fix, about 10%.
```python
W1 = torch.randn((n_in, hidden), generator=g) * (5/3) / n_in**0.5
```
Adding up `n_in` random values makes the total about √n_in times bigger, so divide by that to cancel it. The 5/3 makes up for `tanh` squashing values. This is **Kaiming initialization**.

## What it did
Same model, same 60,000 steps:

| | Start | Train | Val |
|---|---|---|---|
| Before | 26.0 | 2.201 | 2.223 |
| Both fixes | 3.3 | 2.077 | 2.122 |

## Habit
Work out what the starting loss *should* be, then check it. It matters even more in deep networks, where bad starting weights can stop training from working.

## In my own words
<!-- one sentence, written by me -->
