# Loss Function

**Phase 0.3** · Related: [[Training Loop]] · [[Gradient Descent]] · [[Backpropagation]] · [[Neural Network (MLP)]] · Code: `phase0/04_training.ipynb`

## The one-sentence version
A **loss** is a single number that says how wrong the network's predictions are: large when they're bad, 0 when they're perfect. Training means making it smaller.

## Squared error (what I used)
For each example, take `(prediction − target)²`, then add them all up:
```python
loss = 0
for yp, yt in zip(ypred, ys):      # yp = prediction, yt = target ("y true")
    loss += (yp - yt) ** 2
```
| prediction | target | (pred − target)² |
|---|---|---|
| 0.9 | 1.0 | 0.01 (close: tiny penalty) |
| −0.2 | 1.0 | 1.44 (far: big penalty) |
| −1.0 | 1.0 | 4.00 (completely wrong: huge penalty) |

**Why square it?**
1. Every error becomes positive, so misses in opposite directions don't cancel out.
2. Big misses are punished much more than small ones.
3. Easy gradient: the slope of `e²` is `2e`.

(Average instead of sum = **MSE**, mean squared error. Same idea. Later, classification uses **cross-entropy** instead.)

## The key idea
The loss is **just another Value**, built from `*`, `+`, `tanh` and `**`. It's connected through the computation graph to every parameter, so **`loss.backward()` tells all 41 parameters which direction makes the loss smaller.**

## Sanity check: know the range
With tanh outputs in (−1, 1) and targets ±1, each error is at most 2, so the loss is at most 4 × 2² = **16**. My random network started around **5.2–6.5**, which is reasonable for random guessing.

## Mistakes / surprises
- The loss changed every time I ran the cell because `mlp = MLP(...)` was in the **same cell**, which built a new random network each run. Fix: create the model in its own cell and run it once. Added `random.seed(42)` for reproducibility.
- Needed `mlp(x)[0]`: my `Layer` returns a list even for 1 neuron, so `[0]` pulls the single Value out.

## In my own words
<!-- one sentence, written by me -->
