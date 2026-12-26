# Embeddings

**Phase 1.2** · Related: [[MLP Language Model]] · [[Language Modeling (Next-Token Prediction)]] · [[Vectors and Dot Products]] · Code: `phase1/02_mlp_lm.ipynb`

## The one-sentence version
An embedding gives each token a short list of **learned** numbers, so tokens that behave alike can end up close together.

## Why not one-hot?
One-hot rows treat every letter as completely unrelated: `a` is no more like `e` than it is like `q`. With embeddings, what the model learns about one letter can carry over to similar ones.

## In code: it's just a table lookup
```python
C = torch.randn((27, 10), generator=g)   # one row per letter, 10 numbers each
emb = C[X]                               # swap every letter number for its row
```
With 3 letters of context and 2 numbers per letter: `X` is `[228146, 3]` → `C[X]` is `[228146, 3, 2]`.

`C` starts random and is **trained like any other weight** (it's in the `parameters` list). `C[ix]` gives the same result as one-hot `@ C`, just faster.

## My 2D letter map
With 2 numbers per letter I could plot all 27:
- `a e i o` landed in the same area, and `y` was right next to `i`. Nobody told the model what a vowel is.
- Most consonants were in one tight clump.
- `.` sat alone. `q` was far away (rare, so it got few updates).

Only **distances** mean anything. The axes themselves don't.

## Where it comes back
- GPTs start with this same table, with one row per token and hundreds or thousands of numbers per row.
- RAG search (Phase 2) compares embeddings of whole passages to find related text.

## In my own words
<!-- one sentence, written by me -->
