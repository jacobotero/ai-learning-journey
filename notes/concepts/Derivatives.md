# Derivatives

**Phase 0.1** · Related: [[Gradient Descent]] · [[Chain Rule]] · [[Floating-Point Precision]] · Notebook: `phase0/01_derivatives.ipynb`

## The one-sentence version
A derivative answers: **"If I nudge the input a tiny bit, how much does the output change, and in which direction?"** It's the **slope** of the curve at a point.

## Sign and size
| Slope | Meaning |
|---|---|
| Positive | Uphill to the right: increasing x increases f(x) |
| Negative | Downhill to the right: increasing x decreases f(x) |
| Zero | Flat ground: the bottom of a valley (or top of a hill) |
| Big (in absolute value) | Steep: far from the bottom |
| Small | Gentle: close to the bottom |

## Height vs. slope (common mix-up)
- `f(5) = 12` is the **height**: *where am I?*
- The slope at 5 is **6**: *how fast does the height change if I step from here?*

## Measuring it by nudging (numerical derivative)
```
slope ≈ ( f(x + h) − f(x) ) / h
```
- `f(x + h)`: height after a tiny step right
- `f(x)`: height where I am now
- `/ h`: change *per unit* of step (like miles ÷ hours = speed)
- **`h` = the size of the nudge.** Too big gives an average over a curving stretch (inaccurate). Too small and rounding errors take over (see [[Floating-Point Precision]]). Sweet spot for Python floats: `1e-5` to `1e-7`.

```python
def slope(f, x, h):
    return (f(x + h) - f(x)) / h
```

## What I found (f(x) = x² − 4x + 7)
`f` is a made-up "valley" curve standing in for a [[Loss Function]], with its lowest point at x = 2.

| x | slope | reading |
|---|---|---|
| −3 | ≈ −10 | steep, downhill to the right |
| 0 | ≈ −4 | gentler, downhill to the right |
| 2 | ≈ 0 | bottom of the valley |
| 5 | ≈ 6 | uphill to the right |

`h = 0.001` gave 6.001 at x = 5 (the exact answer is 6; the extra .001 comes from `h` having a size). `h = 1e-15` gave **3.55**, which is garbage from rounding error.

## Why it matters for AI
- The curve is the **loss** (how wrong the model is), and x is a **weight**. The derivative tells you which way to nudge the weight to make the model less wrong. That's [[Gradient Descent]].
- Nudging is too slow for real models: it needs one extra model run *per weight* (millions). **Backpropagation** uses the [[Chain Rule]] to get every derivative in one backward pass.
- Nudging stays useful as a **checker** (gradient checking) to test that my autograd engine is correct in 0.2.

## In my own words
<!-- one sentence, written by me -->
