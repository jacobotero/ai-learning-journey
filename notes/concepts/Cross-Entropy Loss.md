# Cross-Entropy Loss

**Phase 0.4** · Related: [[Loss Function]] · [[PyTorch]] · [[Language Modeling (Next-Token Prediction)]] · Code: `phase0/08_mnist.ipynb`

## The one-sentence version
The standard loss for **picking one answer out of many classes**: turn the model's scores into probabilities, then penalize `−log(probability of the correct answer)`.

## Why not squared error?
Squared error on ±1 worked for 2 classes (the moons). With 10 digits there's no single "+1 / −1" target. The model outputs **10 scores** instead, one per class.

## Logits → softmax → loss
```
logits = [0.3, -1.2, 0.8, 4.1, -0.5, 0.0, 1.1, -2.0, 0.6, 0.2]   ← raw scores, one per digit
          0     1    2    3    4     5    6    7     8    9
prediction = argmax = 3
```
1. **Softmax** turns scores into **probabilities**: all positive, adding to 1. A higher score gives a higher probability.
2. **Loss = −log(probability of the correct class):**

| Correct class gets | Loss | |
|---|---|---|
| 0.99 | 0.01 | confident and right: tiny |
| 0.10 | **2.30** | guessing (1 in 10) |
| 0.01 | 4.61 | confident and wrong: big |

## In PyTorch
```python
loss_fn = nn.CrossEntropyLoss()     # does softmax + −log for you
loss = loss_fn(logits, labels)      # logits: (64, 10), labels: (64,) plain digit numbers
```
⚠️ The model must output **raw scores**: **no softmax or tanh after the last layer**.

## Sanity check before training
An untrained 10-class model should give **≈ −log(1/10) = 2.30**. Mine gave **2.31** ✓. If it's wildly different (like 15 or 0.01), something is wired wrong before training even starts.

The loss stuck at ~2.3 for 5 epochs = the model is still guessing. That's how I spotted the optimizer-order bug.

## Where it comes back
A GPT is trained with this exact loss: the "classes" are **every token in the vocabulary**, and the question is "what's the next token?"

## In my own words
<!-- one sentence, written by me -->
