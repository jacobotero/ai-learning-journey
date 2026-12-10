# Training Loop

**Phase 0.3** · Related: [[Loss Function]] · [[Gradient Descent]] · [[Learning Rate]] · [[Backpropagation]] · [[Neural Network (MLP)]] · Code: `phase0/04_training.ipynb`

## The one-sentence version
Training repeats five steps (forward, loss, zero grads, backward, update) so every parameter gets nudged a little toward making the predictions less wrong.

## The recipe
```python
for step in range(50):
    ypred = [mlp(x)[0] for x in xs]            # 1. forward
    loss = 0
    for yp, yt in zip(ypred, ys):              # 2. loss
        loss += (yp - yt) ** 2
    for p in mlp.parameters():                 # 3. zero grads
        p.grad = 0.0
    loss.backward()                            # 4. backward
    for p in mlp.parameters():                 # 5. update
        p.data -= 0.05 * p.grad
    print(step, loss.data)
```
This is the same gradient descent as my 0.1 notebook, now with **41 knobs** instead of 1. Every PyTorch training loop I write later has these same five steps (`optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`).

## Why each step is there
1. **Forward inside the loop:** each step must use the *updated* weights and build a **fresh** graph.
2. **Loss:** one number to minimize (see [[Loss Function]]).
3. **Zero grads:** my `_backward` functions use `+=`, so without resetting, this step's gradients pile on top of last step's.
4. **Backward:** fills `.grad` for every parameter in one pass.
5. **Update, with a minus sign:** the gradient points toward a **higher** loss, so step the other way. The learning rate (0.05) sets the step size.

## My result
Loss went **6.46 → 0.012** in 50 steps:
```
steps 0–8:   6.46 → 0.31    big drops: far from the answer, big gradients
steps 9–49:  0.22 → 0.012   slow tail: close to the answer, small gradients
```
Steep drop, then a long flattening. Almost every training curve looks like this, including the GPT models in Phase 1.

## Hyperparameters
Settings **I choose** (not learned): learning rate, layer sizes, number of steps. 0.05 was the sweet spot **for this network and data**. Change the problem and the best value moves. Tuning them is real ML work; Phase 1 does it systematically with [[Experiment Tracking (W&B)]].

## Mistakes I made
- `p.data - 0.05 * p.grad` **computed the new value and threw it away** (like typing `5 - 2` on its own line). The loss didn't drop. Fix: `-=` to store it back.
- Watch out: running the update cell twice without recomputing the loss runs backward on a **stale graph**. Always alternate forward/loss → update (or just use the loop).

## In my own words
<!-- one sentence, written by me -->
