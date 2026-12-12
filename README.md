# AI from Scratch

I'm learning machine learning by building each piece myself before using the library version. This repo holds the code, the experiments and my notes, phase by phase.

## Phase 0: Foundations (done)

**A scalar autograd engine and neural-network library, written from scratch** (`phase0/autograd/`)
- `engine.py`: a `Value` class that builds a computation graph and runs reverse-mode backpropagation (add, multiply, power, divide, ReLU, tanh), with a topological sort for `backward()`
- `nn.py`: `Neuron`, `Layer` and `MLP` built on the engine
- Tests (`pytest`) check gradients against PyTorch, nodes used more than once, parameter counts and that training lowers the loss
- Trained a 337-parameter MLP on the two-moons dataset to 99% accuracy with my own engine

**Moving to real tools** (`phase0/*.ipynb`, `phase0/cnn/`)
- Rewrote the same network in NumPy as matrix multiplies (about 900× faster than my scalar engine)
- Rebuilt it in PyTorch, first with a hand-written training loop, then with `nn.Sequential` and an optimizer
- MNIST: a 784→128→64→10 network reached **97.38% test accuracy** in 5 epochs on my GPU; a small CNN is in `phase0/cnn/train.py`

## Up next

**Phase 1 (Jan–Feb 2027): a small GPT, every layer hand-written**
- My own tokenizer
- Self-attention, multi-head attention and transformer blocks in PyTorch, with no `nn.Transformer`
- Train a ~10–20M parameter model on TinyStories on an RTX 3050 with mixed precision and gradient accumulation

The full plan is in [notes/roadmap.md](notes/roadmap.md).

## Running it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest phase0/autograd
```

`requirements.txt` pins the CUDA build of PyTorch. On a machine without an NVIDIA GPU, install the CPU build of `torch` instead.

## Repo layout

```
phase0/
├── autograd/      engine, nn library and tests
├── cnn/           MNIST CNN
└── 01–08 *.ipynb  derivatives → chain rule → training → NumPy → PyTorch → MNIST
notes/             concept notes, session logs and the roadmap (an Obsidian vault)
```
