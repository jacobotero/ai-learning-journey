# Decision Boundary

**Phase 0.3** · Related: [[Neural Network (MLP)]] · [[Activation Functions]] · [[Training Loop]] · [[Overfitting and Validation Data]] · Code: `phase0/05_moons.ipynb`

## The one-sentence version
The **decision boundary** is the line (or curve) where a classifier switches its answer from one class to the other. Plotting it shows *what the network actually learned*, not just its accuracy number.

## The dataset: two moons
Two interlocking crescents I generated myself:
```
moon A (+1):  (cos t,      sin t)          t random in [0, π]
moon B (−1):  (1 − cos t,  0.5 − sin t)    flipped, shifted right and down
noise:        + random.gauss(0, noise) on each coordinate
```
**No straight line can separate them.** A single neuron, or any number of layers *without* activations, can only draw a straight boundary. That makes the moons a direct test of why [[Activation Functions]] matter.

`make_moons(n, noise)`: `n` = points per moon, `noise` = how fuzzy (0 = perfect arcs, 0.3 = the moons blur together).

## Training result
`MLP(2, [16, 16, 1])` (337 parameters), mean squared error, learning rate 0.1, 100 steps:
| Steps | Accuracy | What's happening |
|---|---|---|
| 0 | 73% | random network, already partly right (the moons are *mostly* line-separable) |
| 0–20 | 73% → 95% | the easy outer points |
| 20–50 | 95% → 99% | the hard points where the moons hook together, so the boundary **bends** |
| 50–99 | stuck at 99% | loss keeps falling (0.068 → 0.029): getting *more confident*, not more correct |

The last 1% is probably a noisy point sitting in the other moon's territory. Bending around it would be memorizing noise (overfitting).

## How to plot it
Ask the network about **every location**, not just the data:
```
1. Grid of points covering the plot (nested loop, 41 × 26 = 1,066 points)
2. Run each through the network → mlp([x, y])[0].data
3. Scatter the grid, colored by prediction (faint: alpha=0.3)
4. Scatter the real data on top (edgecolors="k")
```
Because predictions range from −1 to 1, the background **shades**: deep color = confident, white = unsure. **The white band is the boundary.**

## What my plot showed
- **A curved boundary**: it dips into the red moon's hollow and wraps around the blue moon's tip. Each of the 32 tanh neurons contributes a bend.
- **The hardest points sit in pale territory**: the ones near where the moons meet.
- **Confident answers where there's no data**: the bottom-left corner is solid red even though no training point is there. **A model is only trustworthy near data like its training data**; elsewhere it guesses, confidently. (Real-world version: *out-of-distribution* inputs. This comes back with LLMs and evals in Phase 2.)

## Mistakes I made
- `math.cos * t`: multiplied the function instead of calling it → `math.cos(t)`. Then `math.cos() * t` (called with nothing).
- Used `set()` instead of `[]`; `xs.append(x, y)` (two arguments; you need one pair: `[x, y]`).
- Put moon B's points into `ys`. `xs` holds **all points**, `ys` holds **all labels**, in matching order.
- `ys.append([1.0])` made a list of lists. A label is one number, so no brackets.
- Grid cell: `gc.append(gc)` (appended the list to itself) and forgot `.data` (matplotlib needs plain numbers, not Values).

## Python/matplotlib I learned
- Splitting pairs into two lists: `px = [p[0] for p in xs]`, `py = [p[1] for p in xs]`
- `plt.scatter(px, py, c=ys, cmap="bwr")`: colors by label; `alpha` = transparency, `s` = marker size
- Nested loops visit every (i, j) combination
- `random.seed(42)` at the top → **Run All** reproduces the exact same data, weights and results

## In my own words
<!-- one sentence, written by me -->
