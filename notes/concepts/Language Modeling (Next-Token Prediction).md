# Language Modeling (Next-Token Prediction)

**Phase 1.1** · Related: [[Cross-Entropy Loss]] · [[Sampling and Temperature]] · [[Training Loop]] · [[Tokenization and BPE]] · Code: `phase1/01_bigram.ipynb`

## The one-sentence version
A language model answers one question over and over: **"given what came before, what's the probability of each possible next token?"** Everything from my bigram to GPT is this same job, just with more context and a smarter way to compute it.

## Tokens: text → numbers
Models only take numbers, so text gets chopped into **tokens**, and each token gets an ID.
- I used **characters** as tokens: 26 letters + `.` = **27** tokens.
- `.` is a special token meaning **start / end of a name**. Without it, the model couldn't learn which letters names *start* with or when to *stop*.
- `stoi` (string → int) and `itos` (int → string) are the tokenizer. Test: `emma` → numbers → `emma` came back ✓ (round-trip test).
- Real LLMs use subword tokens (BPE, Phase 1.3), but the idea is the same.

## The bigram model: only look at the previous character
Every name becomes training pairs (current char → next char):
```
.emma.  →  (. e) (e m) (m m) (m a) (a .)
```
32,033 names → **228,146 pairs**.

### Version 1: counting
1. Count every pair into a **27×27 table `N`**. Row = current char, column = next char. (q→u = 206, n→. = 6763)
2. Turn each **row** into probabilities: divide by the row's sum.
   ⚠️ `P.sum(1, keepdim=True)`: without `keepdim`, broadcasting divides the wrong way and silently gives garbage.
3. That's the whole model. `P[ix]` = "probabilities of what comes after character `ix`".

### Version 2: a neural network that learns the same table
```python
xenc = F.one_hot(xs, num_classes=27).float()   # each input → a row of 26 zeros and one 1
logits = xenc @ W                               # W is 27×27, random at first
loss = F.cross_entropy(logits, ys)
```
**The trick:** one-hot `@ W` just **picks out one row of `W`**. So `W[5]` = logits for "what comes after e". Training pushes `W` until `softmax(W[row])` ≈ the counted probabilities. **Gradient descent rediscovered the count table.** (`W` ≈ log-counts.)

- Needed **lr = 50** (!). Each row only gets gradient from its own pairs, averaged over all 228K, so the gradients are tiny. There's no universal "good" learning rate.
- Why bother, if counting is exact? **Counting only works for this tiny model.** With more context (1.2) or attention (1.4) there's no table to count, but the same `logits → cross_entropy → backward → update` loop still works. Only the `logits = ...` line gets fancier.

## Measuring it: average negative log-likelihood
Quality = how much probability the model gave to what *actually* came next, across all 228K pairs:
```
loss = −(1/n) · Σ log P(next | current)
```
This is exactly **cross-entropy**. Lower = better.

| Model | Loss |
|---|---|
| Uniform guessing, −log(1/27) | 3.30 |
| Neural bigram, step 0 (random `W`) | 3.76 (worse than guessing: confidently wrong) |
| Neural bigram, after 200 steps (lr 50) | **2.463** |
| Counting, smoothed | **2.4544** |
| Counting, unsmoothed | 2.4541 (the best any bigram can do on this data) |

The network got within 0.01 of counting and was still creeping down. It can approach 2.454 but never beat it, because counting already *is* the optimum.

## Smoothing: never say "impossible"
`andrejq`: the pair **j→q never appears** in the data, so P = 0 → log(0) = −∞ → **loss = infinity**. One unseen pair breaks everything.
Fix: **add-one (Laplace) smoothing**: `P = (N + 1).float()` before normalizing. Every pair gets a tiny chance.
- Costs a little on the training data (2.4541 → 2.4544), but the model no longer calls new names "impossible".
- This is my first taste of **regularization in an LM**: give up a bit of training fit to generalize better. (The neural version has an equivalent: penalize big `W` values, pulling the probabilities toward uniform.)

## What a bigram can't do
Samples were **mostly gibberish**, because it only sees one character back. It doesn't know it's in the middle of a name. More context = 1.2 (MLP language model) → 1.4 (attention).

## In my own words
<!-- one sentence, written by me -->
