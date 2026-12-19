# CNNs (Convolutional Neural Networks)

**Phase 0 side quest** · Related: [[Vectors and Dot Products]] · [[Neural Network (MLP)]] · [[Tensors]] · [[PyTorch]] · Code: `phase0/cnn/train.py`

## The one-sentence version
A CNN slides small learned **filters** across an image, so it keeps the 2-D layout and finds the same pattern (an edge, a curve) anywhere in the image with very few weights.

## What's wrong with the MLP for images
`flatten` turns a 28 × 28 image into 784 unrelated numbers:
- It throws away **which pixels are neighbors**. To an MLP, pixel 100 and pixel 101 are as unrelated as pixel 100 and pixel 700.
- It learns "a stroke in the top-left" **separately** from "a stroke in the bottom-right," even though they're the same kind of thing.

## A convolution = a sliding dot product
A 3 × 3 **filter** (9 learned weights) slides over every position and computes a dot product with the patch under it:
```
image patch      filter (learned)
[0.0 0.9 0.1]    [-1  1  0]
[0.0 0.8 0.2]  · [-1  1  0]   → "how much does THIS spot match my pattern?"
[0.0 0.9 0.0]    [-1  1  0]      (this one detects a vertical edge)
```
The result is a new grid, a **feature map**, that's bright wherever the pattern appears. It's the same pattern detector as a neuron, but:
- **Local:** it looks at a small neighborhood, so the 2-D layout is kept.
- **Weight sharing:** the same 9 weights are reused at every position, so an edge detector finds edges anywhere.

## The pieces
- **Channels:** each filter makes one feature map. 16 filters → 16 channels (the same word as the `1` in `(1, 28, 28)`).
- **`MaxPool2d(2)`:** keeps the strongest value in each 2 × 2 block, so 28 × 28 → 14 × 14. Less work, and it keeps the important signal.
- **Deeper conv layers** look across *all* the previous maps, combining edges into curves and loops.
- **`padding=1`:** a 1-pixel border so the 3 × 3 filter fits at the edges and the size stays the same.
- End with `nn.Flatten()` + `nn.Linear` layers, like the MLP.

## My architecture (shapes for one image)
```
input                                   (1, 28, 28)
Conv2d(1, 16, 3, padding=1) + ReLU      (16, 28, 28)
MaxPool2d(2)                            (16, 14, 14)
Conv2d(16, 32, 3, padding=1) + ReLU     (32, 14, 14)
MaxPool2d(2)                            (32, 7, 7)
Flatten                                 (1568,)      = 32 × 7 × 7
Linear(1568, 128) + ReLU                (128,)
Linear(128, 10)                         (10,)        digit scores
```
**No `images.flatten(1)` in the loop anymore.** The CNN needs the 2-D images; flattening happens inside the model.

## Result: 98.83% (vs. 97.54% for the MLP)
Same data, epochs and optimizer → **about half the mistakes** (117 vs. 246 out of 10,000). Average loss per epoch: 0.223 → 0.061 → 0.044 → 0.033 → 0.027.

## The parameter surprise
| Layer | Params |
|---|---|
| Conv2d(1, 16): 1 × 16 × 9 + 16 | 160 |
| Conv2d(16, 32): 16 × 32 × 9 + 32 | 4,640 |
| Linear(1568, 128) | 200,832 |
| Linear(128, 10) | 1,290 |
| **Total** | **206,922** |

**The conv layers that do the "seeing" are only 4,800 parameters (about 2%).** The MLP had 109K parameters and made twice as many mistakes. **The right structure for the data beats a bigger model.** (Transformers are the same idea for text.)

Checkpoint size check: 206,922 × 4 bytes (float32) ≈ **831 KB** ✓

## Script habits I picked up
- A `.py` script runs fresh top to bottom: no stale kernel state. Run from the project root: `python phase0/cnn/train.py`.
- Relative paths (`root="data"`, `"checkpoints/..."`) are relative to **where you run it from**.
- `torch.manual_seed(0)` gives near-identical runs. cuDNN can still change the last digits (98.89% vs. 98.83%).
- `model.train()` / `model.eval()` as a pair; average loss per epoch (`total += loss.item()`, reset each epoch).
- `torch.save(model.state_dict(), "checkpoints/mnist_cnn.pt")` with `os.makedirs("checkpoints", exist_ok=True)` first.

## Mistakes / surprises
- **"CUDA error: out of memory" with an empty GPU (0 MB used).** The real cause was low **system** memory: 4 notebook kernels were still running, and loading cuDNN needs regular RAM. Shutting the kernels down fixed it.
- **GPU errors are asynchronous:** the traceback pointed at the loss line, not the line that actually failed.

## In my own words
<!-- one sentence, written by me -->
