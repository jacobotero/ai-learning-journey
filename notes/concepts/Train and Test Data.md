# Train and Test Data

**Phase 0.4** · Related: [[Overfitting and Validation Data]] · [[Training Loop]] · [[Cross-Entropy Loss]] · [[Evals]] · Code: `phase0/08_mnist.ipynb`

## The one-sentence version
Train on one set of examples and grade on a **separate set the model has never seen**, so the score measures real learning, not memorization.

## MNIST: what the model was doing
- **Input:** a 28 × 28 grayscale image of a handwritten digit = **784 numbers** from 0 (black) to 1 (white)
- **Output:** 10 scores, one per digit. The highest score is the guess.
- **Learning:** shown 60,000 images **with the right answers** (*supervised learning*). It was never told what a 5 looks like; it learned from the examples.
- Neurons are pattern detectors (dot products): roughly, layer 1 responds to strokes and regions, layer 2 to bigger shapes, and the output combines them into digit scores. All of that came from random starting weights plus about 4,700 small nudges.

## The two cells
| | Training cell | Test cell |
|---|---|---|
| Data | `train_loader` (60,000) | `test_loader` (10,000, never seen) |
| Changes weights? | **Yes**: `zero_grad` → `backward` → `step` | **No**: no optimizer, no backward, `torch.no_grad()` |
| Uses labels for | learning | **grading only** (`preds == labels`) |
| Mode | `model.train()` (default) | `model.eval()` |

Studying with the answer key vs. having your exam graded against it.

**Why it matters:** graded on training images, a model could score high by memorizing them. Testing on unseen handwriting checks that it learned what digits *look like*.

## Mini-batches and epochs
- **Mini-batch:** 64 images per step, not all 60,000. Each gradient is a noisy *estimate*, but you get 938 updates per pass instead of 1, and it fits in GPU memory. The noise is the "stochastic" in SGD.
- **Epoch:** one full pass over the training data (938 batches: 937 × 64 + one batch of 32).
- `DataLoader(train_data, batch_size=64, shuffle=True)` shuffles each epoch; the test set doesn't need shuffling.
- Last-batch loss bounces around (0.06 ↔ 0.24), so don't judge a model by training loss. Use test accuracy.

## My result
`Linear 784→128, ReLU, Linear 128→64, ReLU, Linear 64→10` (109,386 params), Adam, 5 epochs, GPU:
**97.38% test accuracy** (97.56% on a re-run) ✓ (target was ≥ 97%)

## The knowledge lives in the weights
- Same architecture with random weights → about **10%** (guessing). Trained → **97%**. Only the weight values differ.
- After a kernel restart, `model` doesn't exist at all (`NameError`), and the trained weights are **gone**. Save them with `torch.save(model.state_dict(), ...)`.

## Data hygiene
- `torchvision.datasets.MNIST(root="data", download=True, transform=transforms.ToTensor())`. `ToTensor` scales pixels 0–255 → 0–1 (normalization).
- `data/` is gitignored: datasets never go in git (anyone can re-download them).

## In my own words
<!-- one sentence, written by me -->
