# AI from Scratch

I'm learning machine learning by building each piece myself before using the library version. This repo holds the code, the experiments and my notes, phase by phase.

## Results so far

| What | Built with | Result |
|---|---|---|
| Two-moons classifier (337 params) | **my own autograd engine** | 99% accuracy |
| MNIST digit classifier (MLP, 109K params) | PyTorch on an RTX 3050 | **97.4% test accuracy** |
| MNIST digit classifier (CNN, 207K params) | PyTorch on an RTX 3050 | **98.8% test accuracy** |
| Titanic survival (tabular) | pandas + scikit-learn | 80.5% test accuracy (baseline: 61.8%) |

## Phase 0: Foundations (done)

**A scalar autograd engine and neural-network library, written from scratch** (`phase0/autograd/`)
- `engine.py`: a `Value` class that builds a computation graph and runs reverse-mode backpropagation (add, multiply, power, divide, ReLU, tanh), with a topological sort for `backward()`
- `nn.py`: `Neuron`, `Layer` and `MLP` built on the engine
- Tests (`pytest`) check gradients against PyTorch, nodes used more than once, parameter counts and that training lowers the loss
- Trained a 337-parameter MLP on the two-moons dataset to 99% accuracy with my own engine, and plotted the curved decision boundary it learned

**Moving to real tools** (`phase0/*.ipynb`, `phase0/cnn/`)
- Rewrote the same network in NumPy as matrix multiplies (about 800–900× faster than my scalar engine)
- Rebuilt it in PyTorch, first with a hand-written training loop, then with `nn.Sequential` and an optimizer
- MNIST: a 784→128→64→10 network reached **97.38% test accuracy** in 5 epochs on my GPU
- A small CNN (`phase0/cnn/train.py`, a standalone training script) reached **98.83%**, with 55% fewer mistakes than the MLP. Its two convolution layers hold only 4,800 of its 207K parameters

**Classic ML on tabular data** (`phase0/09_titanic.ipynb`)
- Cleaned the Titanic passenger data with pandas: dropped columns that leak the answer (lifeboat and body numbers), one-hot encoded categories, and filled missing values using training-set statistics only
- Compared logistic regression and random forests against a majority-class baseline, and closed a 17-point train/test overfitting gap by limiting tree depth

## Up next

**Phase 1 (Jan–Feb 2027): a small GPT, every layer hand-written**
- My own tokenizer
- Self-attention, multi-head attention and transformer blocks in PyTorch, with no `nn.Transformer`
- Train a ~10–20M parameter model on TinyStories on an RTX 3050 with mixed precision and gradient accumulation

The full plan is in [notes/roadmap.md](notes/roadmap.md).

## How I work

I write all the code in this repo myself. I use Claude (Anthropic's AI assistant) as a tutor and code reviewer: it explains concepts, gives hints when I'm stuck, and reviews each milestone's pull request with line comments. Each milestone goes through a branch → pull request → review → merge.

My notes on every concept, including the mistakes I made along the way, are in [notes/](notes/).

## Running it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest phase0/autograd          # 10 tests: engine + nn library
python phase0/cnn/train.py      # trains the MNIST CNN, saves checkpoints/mnist_cnn.pt
```

`requirements.txt` pins the CUDA build of PyTorch. On a machine without an NVIDIA GPU, install the CPU build of `torch` instead (the CNN script falls back to the CPU automatically). MNIST and the Titanic data download automatically on first run.

## Repo layout

```
phase0/
├── autograd/      engine, nn library and tests
├── cnn/           MNIST CNN training script
└── 01–09 *.ipynb  derivatives → chain rule → dot products → training → two moons
                   → NumPy → PyTorch → MNIST → Titanic
notes/             concept notes, session logs and the roadmap (an Obsidian vault)
```
