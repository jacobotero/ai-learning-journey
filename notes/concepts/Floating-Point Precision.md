# Floating-Point Precision

**Phase 0.1** · Related: [[Derivatives]] · comes back in Phase 1 (mixed precision training)

## The one-sentence version
Computers store decimal numbers (`float`) with only about **16 significant digits**. Everything beyond that gets rounded, and tiny rounding errors can blow up.

## What I saw
Measuring the slope of f(x) = x² − 4x + 7 at x = 5 (true answer: 6):
| h | result |
|---|---|
| 0.001 | 6.001 (good) |
| 1e-15 | **3.55** (garbage) |

Why: `f(5) = 12.000000000000000` and `f(5 + 1e-15) = 12.000000000000006`. The real change sits at the edge of what the computer can store, so the difference is mostly rounding error. Then dividing by the tiny `h` **magnifies** that error.

Analogy: measuring a hill with a millimeter ruler using a step the width of an atom.

## Takeaways
- For numerical derivatives, use `h` ≈ `1e-5` to `1e-7`. Not too big, not too small.
- **Subtracting two nearly-equal numbers loses precision**. This is called catastrophic cancellation.

## Why it matters for AI
- Python floats are 64-bit (~16 digits). GPUs often train with **16-bit floats** (~3-4 digits) to save memory and run faster. I'll use them in Phase 1 to fit training into 4 GB of VRAM.
- With only 3-4 digits, rounding problems like this one are a real danger. Tricks like **loss scaling** and **bfloat16** exist to handle them.

## In my own words
<!-- one sentence, written by me -->
