# Learning Rate

**Phases 0–1.2** · Related: [[Gradient Descent]] · [[Training Loop]] · [[MLP Language Model]]

## The one-sentence version
How big a step to take on each update: `p -= lr * p.grad`.

- **Too small:** barely moves. **Too big:** jumps around or blows up.
- **There's no universal right value.** The bigram needed **50** (tiny gradients). The MLP language model used **0.1**.

## Mini-batches make it noisy
Each step looks at only 32 or 64 examples, so the printed loss jumps around (2.2 one time, 2.9 the next). To compare models, use the loss over a **whole split**.

## Learning rate decay
Start with big steps, then shrink them so the model can settle instead of bouncing around:
```python
lr = 0.1 if k < 40000 else 0.01
```
In a test of the 10D model, val was 2.369 when the rate dropped at step 40,000 and 2.223 at step 60,000. Making the model bigger **without** training longer or decaying the rate didn't help at all (val 2.421 vs. 2.399 for the small one).

## In my own words
<!-- one sentence, written by me -->
