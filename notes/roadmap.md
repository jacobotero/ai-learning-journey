# Roadmap: From Zero to a Shipped AI System

**Mission:** learn as much as possible, including common and trending AI tech, and end with resume-worthy projects for AI/ML Engineer roles.
**Pace:** 10-20 hrs/week. Core plan Dec 2026 → May 2027; summer 2027 = buffer to go deeper before fall 2027 new-grad applications (graduating Dec 2027).
**Compute:** RTX 3050 laptop (4 GB VRAM) + free Colab/Kaggle GPUs for bigger jobs.
**How:** I write the code; Claude tutors, reviews, and gives hints.

## Timeline
| Phase | When | Outcome |
|---|---|---|
| 0: Foundations | Dec – early Jan | Autograd engine from scratch, neural nets that learn |
| 1: Mini language model | Jan – Feb | Own tokenizer + small GPT trained on my GPU |
| 1.5: Make it your own | ~3-4 wks, early Mar | Experiment sprint + write-ups |
| 2: Headline project | mid-Mar – May | Deployed, measured AI system solving a real problem |

## Phase 0: Foundations
- [x] **0.0 Setup:** git + private GitHub repo, Obsidian, Python 3.13 venv, Jupyter, PyTorch with CUDA (`torch.cuda.is_available()` → True)
- [x] **0.1 Math refresh:** derivatives, chain rule (vectors + dot products moved to 0.3, where neurons need them)
- [x] **0.2 Autograd engine:** scalar `Value` class (+, *, pow, tanh/relu) with `backward()`. Tests: gradients match finite differences and PyTorch
- [x] **0.3 Tiny NN library:** (starts with vectors + dot products) Neuron → Layer → MLP on my engine. Train on a 2D toy dataset, plot the decision boundary
  - Dot products · Neuron/Layer/MLP + `parameters()` · training loop · two moons at **99%** with a curved decision boundary · 10 tests passing · PR #3 merged
- [x] **0.4 Real tools:** NumPy version, then PyTorch. MNIST classifier on GPU ≥ 97% test accuracy
  - NumPy vectorized layers (~825–920× faster than my engine) · PyTorch moons (raw tensors → `nn.Sequential` + `optim`) · **MNIST MLP 97.38–97.56%** · PR #4 merged
- [x] **Side quests:** a CNN (as a `.py` training script) · one pandas + scikit-learn exercise · ~~MNIST in TensorFlow/Keras~~ (skipped: PyTorch is the main framework)
  - CNN **98.83%** (PR #5) · Titanic: baseline 61.8% → **80.5%**, leakage + overfitting caught (PR #6)
- [x] **Phase 0 wrap-up:** repo README ✓ · decided to keep the repo private for now

**Phase 0 complete (Dec 18, 2026)** ✅

Companion: Karpathy's *Neural Networks: Zero to Hero*. Rule: watch, close the video, rebuild from memory.

## Git & GitHub skills (learned along the way, starting Phase 0.2)
- [x] Branch per milestone → open a **pull request** → Claude reviews it (like a real code review) → merge (PRs #1 and #2, 0.2; PR #3, 0.3; PR #4, 0.4)
- [ ] **Issues** for milestones and bugs; a **Projects** board to track the roadmap
- [ ] **GitHub Actions:** run pytest automatically on every push (from Phase 0.2, not just Phase 2)
- [ ] Merge conflicts, rebasing, undoing mistakes (`revert`, `reset`, `reflog`). Partly done in 0.2: `--amend`, `--force-with-lease`, `reflog` + `cherry-pick` rescue
- [ ] Polished READMEs, a profile README, releases/tags when phases ship

## Phase 1: Mini language model
Every layer hand-written in PyTorch. No `nn.Transformer` / `nn.MultiheadAttention`.
- [ ] **1.1** Character-level bigram model + sampling
- [ ] **1.2** MLP language model with embeddings, train/val split
- [ ] **1.3** BPE tokenizer from scratch (round-trip + unicode tests)
- [ ] **1.4** Transformer: self-attention → multi-head → blocks (residuals, layernorm). Read *Attention Is All You Need*
- [ ] **1.5** Train a ~10-20M param GPT on TinyStories on the 3050 (mixed precision, gradient accumulation), tracked in Weights & Biases
- [ ] **Deliverable:** public repo + write-up with loss curves, samples, lessons learned
- [ ] Brainstorm the Phase 2 problem during this phase

## Phase 1.5: Make it your own (pick 2-3, each gets a write-up)
- [ ] Scaling study (model size / data / context length vs. loss)
- [ ] KV-cache (tokens/sec before vs. after) and/or int8 quantization (memory, speed, quality)
- [ ] Architecture variant: RoPE, grouped-query attention, or mixture-of-experts
- [ ] Retrain on my own dataset
- [ ] Compare my tokenizer vs. HF `tokenizers` / `tiktoken`

## Phase 2: Headline project
Problem criteria: I care about it, data is obtainable, quality is measurable, someone besides me would use it.
1. [ ] Baseline: open-weights model or LLM API, naive prompting
2. [ ] Eval set + metrics **before** improving anything
3. [ ] RAG: embeddings, chunking, vector DB, hybrid search, reranking
4. [ ] LoRA/QLoRA fine-tune (Colab/Kaggle or ≤ ~$30 rented GPU)
5. [ ] Tool calling / agent features + an MCP server
6. [ ] Compare every version against the baseline with real numbers
7. [ ] Deploy: FastAPI + Docker + React/Next.js, GitHub Actions running evals
8. [ ] Write-up + demo video

## Done means
- Phase 0: autograd tests pass; toy classifier separates the data; MNIST ≥ 97%
- Phase 1: tokenizer tests pass; validation loss falls steadily; samples are readable stories
- Phase 2: evals run in one command; scores recorded per version; app live at a public URL

## Resume artifacts
Public repos with clean READMEs, one write-up per phase, a live Phase 2 demo, and concrete numbers.
