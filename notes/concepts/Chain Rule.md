# Chain Rule

**Phase 0.1** · Related: [[Derivatives]] · [[Backpropagation]] · [[Autograd]] · Notebook: `phase0/02_chain_rule.ipynb`

## The one-sentence version
To find how the start of a chain affects the end, **multiply the slopes of each link** along the way.

## Gears intuition
Gear A turns B 3×, B turns C 2×, so A turns C **3 × 2 = 6×**. Each link only needs to know its own local slope.

## My chain
```
x  ──(×3)──►  a  ──(+1)──►  b  ──(squared)──►  L
2              6              7                 49
```
| Step | Local slope | At the value it receives |
|---|---|---|
| `a = 3 * x` | always 3 | 3 |
| `b = a + 1` | always 1 | 1 |
| `L = b ** 2` | 2 × b | 14 (at b = 7) |

**3 × 1 × 14 = 42.** That matched the slope of the whole chain measured by nudging (`slope(g, 2, 1e-6)` ≈ 42).

## Why multiply, not add
Follow a nudge: x changes 0.001, so a changes 3 × 0.001 = 0.003, b changes 1 × 0.003 = 0.003, and L changes 14 × 0.003 = **0.042**. Each step **scales the already-scaled change** from the step before. No step ever sees the original nudge.

## Mistakes I made (and what they taught me)
- Printed `step1(2)`, `step2(6)`, `step3(7)` → 6, 7, 49. Those are **values**, not slopes. (But that was a **forward pass**: pushing the input through every step.)
- Measured every step's slope at x = 2 and got 12, not 42. Each step must be measured at **the value it actually receives in the chain**. So you need the forward pass first.
- That "wrong" 12 = 3 × 1 × **4** revealed step3's slope at b = 2 is 4. So the slope of b² is **2 × b**.

## Lines vs. curves
- Straight lines (`3x`, `a + 1`) have the **same slope everywhere**.
- Curves (`b²`) have a slope that **depends on where you are**.

## Shortcut slope rules (exact, no nudging)
| Operation | Slope |
|---|---|
| `c * x` | c |
| `x + c` | 1 |
| `x ** 2` | 2x |
| `x ** n` | n · x^(n−1) |

My autograd engine (0.2) has one rule like this per operation.

## In my own words
<!-- one sentence, written by me -->
