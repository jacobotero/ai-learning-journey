# Overfitting and Validation Data

**Phase 0** · Related: [[Train and Test Data]] · [[Decision Boundary]] · [[Data Leakage]] · [[Classic ML with scikit-learn]] · Code: `phase0/09_titanic.ipynb`, `phase0/05_moons.ipynb`

## The one-sentence version
**Overfitting** is when a model memorizes its training data, noise and quirks included, instead of learning the general pattern. You spot it as a big gap between training accuracy and test accuracy.

## How I saw it
| Model (Titanic) | Train | Test | Gap |
|---|---|---|---|
| Random forest, unlimited depth | 96.8% | 79.8% | **17.0** ← memorizing |
| Random forest, `max_depth=5` | 84.0% | 80.5% | 3.5 |
| Logistic regression (one neuron) | | 80.5% | |

The unlimited forest grew trees deep enough to memorize individual passengers. **The training score is not the model's real score; the test score is.**

Earlier hint in the moons: bending the decision boundary around one noisy point would be memorizing noise. That's why 99% was a better result than chasing 100%.

## Regularization: restricting the model so it can't memorize
- `max_depth=5` limited the tree depth: train went down (96.8 → 84.0), test held (79.8 → 80.5). **That pattern (train down, test steady or up) is the signature of regularization working.**
- `max_depth` is a **hyperparameter**, like the learning rate: chosen by me, not learned.
- Neural-network versions come later: dropout, weight decay, early stopping.

## More complex isn't automatically better
One neuron (logistic regression) tied a hundred trees. On small, simple data, extra capacity mostly goes into memorizing.

## Don't over-read small differences
The test set had 262 passengers, so **0.7 points ≈ 2 passengers**. A different random split could flip which model "wins." Small test sets give noisy scores. (Proper handling: Phase 2 evals.)

## Validation data (coming in Phase 1)
If I tune hyperparameters (depth, learning rate) by checking the **test** score over and over, I'm slowly fitting to the test set, which is a form of leakage. The fix is a **third split**:
```
train      → fit the model
validation → choose hyperparameters, decide when to stop
test       → touch ONCE at the end for the honest final number
```
The GPT in Phase 1 uses a train/validation split, and its validation loss curve is how I'll catch overfitting there.

## In my own words
<!-- one sentence, written by me -->
