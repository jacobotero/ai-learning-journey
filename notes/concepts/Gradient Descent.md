# Gradient Descent

**Phase 0.1** · Related: [[Derivatives]] · [[Learning Rate]] · [[Loss Function]] · [[Backpropagation]]

## The one-sentence version
**Always step in the opposite direction of the slope**, a little at a time, until you reach the bottom of the valley.

## The rule
```
x = x - learning_rate * slope
```
- Slope **positive** (uphill to the right) → x moves **left** → downhill
- Slope **negative** (uphill to the left) → subtracting a negative moves x **right** → downhill
- Slope **≈ 0** → x barely moves → you're at the bottom

I worked this out from first principles in 0.1, question 3: "at x = 5 the slope is positive, so move left."

## Why it matters for AI
- The valley is the **loss**: how wrong the model is. The bottom is where the model is *least* wrong (not necessarily zero; in my example the bottom was at height 3).
- A real model has **millions of weights**, so instead of one slope you have one per weight (all together, that's the **gradient**). Same rule, applied to every weight at once.
- This is how virtually every neural network learns, from my tiny MLP to GPT and Claude.
- Big slope means far from the bottom, so steps are naturally bigger; small slope means close, so steps are smaller.

## Things to learn next
- [[Learning Rate]]: the "small number." Too big and you overshoot the valley; too small and training takes forever.
- [[Backpropagation]]: how to get the slope for *every* weight efficiently (via the [[Chain Rule]]).
- In 0.2/0.3 I'll write the actual training loop that does this.

## In my own words
<!-- one sentence, written by me -->
