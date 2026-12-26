# MLP Language Model

**Phase 1.2** · Related: [[Embeddings]] · [[Language Modeling (Next-Token Prediction)]] · [[Weight Initialization]] · [[Learning Rate]] · [[Overfitting and Validation Data]] · Code: `phase1/02_mlp_lm.ipynb`

## The one-sentence version
Look at the last few letters instead of just one, and let a small neural network predict the next.

## Why not keep counting?
Counting with 3 letters of context needs 27³ = 19,683 rows (over 530,000 cells) for only 228,146 examples. Most would be empty, and it gets worse with every extra letter.

## The dataset: a sliding window
```
...  →  e
..e  →  m
.em  →  m
emm  →  a
mma  →  .
```
`context = context[1:] + [ix]` drops the oldest letter and adds the newest. It has to come **after** saving the example, or the answer leaks into the input.

## The network
```
X → emb = C[X] → flat (.view) → h = tanh(flat @ W1 + b1) → logits = h @ W2 + b2 → loss
```
`Y` (the answers) is used **only** in the loss. A weight matrix has shape (numbers in, numbers out).

## Results
| Change | Params | Train | Val |
|---|---|---|---|
| 3 letters, 2D embeddings, 100 hidden, 30k steps | 3,481 | 2.400 | 2.399 |
| 10D embeddings, 200 hidden, 60k steps, lr decay | 11,897 | 2.201 | 2.223 |
| + better starting weights | 11,897 | 2.077 | 2.122 |
| + block_size 5 | 15,897 | 1.989 | 2.063 |
| block_size 8 instead | 21,897 | 1.969 | 2.061 |
| **block_size 5, batch size 64 (final)** | 15,897 | **1.969** | **2.057** |

**Final test loss: 2.055**, scored once at the end. The bigram got about 2.45.

- Equal train and val at 2.40 meant **underfitting**: the model was too small and undertrained, not memorizing.
- Going from 3 to 5 letters helped a lot (−0.059). From 5 to 8 barely did (−0.002).

## The limit of this design
All the letters are glued into one row, with separate weights for each position. What it learns about `a` in position 2 doesn't carry over to position 6. Attention (1.4) fixes this.

## Bugs I hit
- `X.append(ix)` instead of `X.append(context)`: the inputs were the answers. The **shape** gave it away (`[228146]`, not `[228146, 3]`).
- `loss.backward()` indented inside the `for p in parameters` loop → "backward through the graph a second time".
- `p -= 0.1` without `* p.grad`: moves every number, learns nothing.

## In my own words
<!-- one sentence, written by me -->
