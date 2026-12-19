# Data Leakage

**Phase 0 side quest** · Related: [[Train and Test Data]] · [[Classic ML with scikit-learn]] · [[Overfitting and Validation Data]] · [[Evals]] · Code: `phase0/09_titanic.ipynb`

## The one-sentence version
**Leakage** is when information about the answer sneaks into the model's inputs or training process, information you wouldn't actually have at prediction time. The model looks amazing in testing and fails in real use.

## The test question
For every feature and every preprocessing step, ask:
> **"Would I actually have this at the moment I make the prediction?"**

If not, it's leakage.

## Type 1: features that contain the answer
Titanic had two:
- **`boat`** (lifeboat number): in a lifeboat → almost certainly survived. The column basically *is* the label.
- **`body`** (recovered body number): has one → died.

Both are only known **after** the sinking, but the model is supposed to predict survival from what's known **before** (class, age, sex, fare). Training on them would give about 100% accuracy and a useless model. **Dropped both.**

## Type 2: preprocessing that peeks at the test set
Filling missing ages with the median of **all** the data lets test-set information into training. It's subtle but real. The correct order:
1. **Split first** (`train_test_split`)
2. Compute statistics (median, mean, scaling) on **`X_train` only**
3. Use those same numbers to fill/transform **both** train and test

```python
age_median = X_train["age"].median()
X_train["age"] = X_train["age"].fillna(age_median)
X_test["age"] = X_test["age"].fillna(age_median)
```
Why: in real use, "test data" means new examples arriving one at a time. You can't compute statistics over data you haven't seen yet.

## Why it matters later
- **Phase 2 evals:** a benchmark the model has seen during training (or a prompt that hints the answer) measures nothing.
- Leakage is one of the most common reasons ML results look great and then turn out to be fake: Kaggle, research papers, real products.

## In my own words
<!-- one sentence, written by me -->
