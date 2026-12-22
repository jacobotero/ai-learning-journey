# Sampling and Temperature

**Phase 1.1** (temperature: later in Phase 1) · Related: [[Language Modeling (Next-Token Prediction)]] · [[Cross-Entropy Loss]] · Code: `phase1/01_bigram.ipynb`

## The one-sentence version
A language model gives **probabilities** for the next token. **Sampling** = rolling weighted dice with those probabilities, appending the result, and repeating. That's how text gets *generated*.

## The generation loop
```
ix = 0                                   ← start at "." (start token)
loop:
    probs = model's probabilities for what follows ix
    ix = draw one index from probs      ← torch.multinomial
    if ix == 0: stop                     ← "." again = end of name
    append itos[ix]
```
`torch.multinomial(probs, num_samples=1, replacement=True, generator=g)` picks index `i` with probability `probs[i]`. `.item()` turns the 1-element tensor into a plain int.

The model **feeds on its own output**: each sampled character becomes the input for the next step. GPT generates text exactly this way, one token at a time.

## Seeds = reproducible randomness
`g = torch.Generator().manual_seed(2147483647)` → the same "random" draws every run. Useful for comparing two models fairly: same seed, same dice rolls, so any difference in output comes from the **probabilities**.

## Why not just pick the most likely character? (greedy decoding)
Greedy = always take `argmax`. From `.`, the most likely first letter is **a**. After **a**, the most likely next is **.** (6640 vs a→n 5438). So greedy prints **"a"** every single time. Picking the top choice each step ≠ the most realistic sequence. Randomness gives variety.

## Bugs I hit
- `ix is not defined`: ran the `multinomial` line outside the loop, before `ix` existed.
- `out.append(ix)` appended **numbers**, so `"".join(out)` failed. I needed `itos[ix]`.

## Temperature (coming later)
A knob that sharpens or flattens the probabilities before sampling: low = safer and more repetitive, high = more creative and more chaotic. We'll add it once the model is good enough for it to matter.

## In my own words
<!-- one sentence, written by me -->
