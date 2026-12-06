# Backpropagation

**Phase 0.1 (concept) → built in 0.2** · Related: [[Chain Rule]] · [[Gradient Descent]] · [[Autograd]] · [[Derivatives]]

## The one-sentence version
Compute the slope of the loss with respect to **every** value in the network in **one backward sweep**, by applying the [[Chain Rule]] from the end back to the start.

## The problem it solves
Nudging (numerical derivatives) needs one full run of the network **per weight**. 1 million weights means ~1 million runs for a *single* training step. Training takes thousands of steps, and big models have billions of weights. Impossible.

## How it works (on my chain)
```
FORWARD pass (compute values):   x=2  →  a=6  →  b=7  →  L=49

BACKWARD pass (compute slopes, starting at the end):
  dL/dL = 1
  dL/db = 1  × 14 = 14     (step3's local slope: 2 × b = 14)
  dL/da = 14 × 1  = 14     (step2's local slope: 1)
  dL/dx = 14 × 3  = 42 ✓   (step1's local slope: 3)
```
(`dL/db` is notation for "the slope of L with respect to b": how much L changes per nudge of b.)

One sweep gave the slope for **every** value: b, a, and x. In a real network the weights are spread along the chain, and they all get their slopes in this same sweep.

**Cost:** one forward + one backward pass ≈ 2-3 network runs, instead of a million.

## What each step needs during the backward pass
1. **Its input value from the forward pass** (step3 needed b = 7 to know its slope was 14). That's why forward comes first.
2. **The slope handed back from the step after it.**

Multiply the two, then pass the result back to the step before.

## Where it fits
- Backprop computes the slopes (the **gradient**). [[Gradient Descent]] uses them to update the weights.
- Training loop: forward pass → loss → backward pass → update weights → repeat.
- [[Autograd]] = software that does backprop automatically. I build my own in 0.2 (a `Value` class that stores each value, its slope, and how to pass slopes backward).

## In my own words
<!-- one sentence, written by me -->
