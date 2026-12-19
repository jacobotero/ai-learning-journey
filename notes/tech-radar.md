# Tech Radar

Confidence: 1 = heard of it · 2 = followed a tutorial · 3 = used it in my project · 4 = could explain it in an interview · 5 = could teach it

| Tool | Category | What I used it for | Confidence | Phase |
|---|---|---|---|---|
| Git / GitHub | Dev tools | Branches, commits, PRs + review, merge, `--amend`, `--force-with-lease`, `reflog` + `cherry-pick` rescue, `diff` / `restore`, `branch -d` | | 0 |
| Obsidian | Dev tools | This learning journal | | 0 |
| Python venv | Dev tools | Project-only Python 3.13 environment (`.venv`) | | 0 |
| NumPy | Numerical computing | Vectorized layers (`@`, broadcasting, `np.tanh`), batching, ~920× faster than my engine (0.4) | | 0 |
| torchvision | Data | Downloading MNIST, `transforms.ToTensor()` (0.4) | | 0 |
| Jupyter | Dev tools | Notebooks for 0.1 math, dot products, training loops, two moons (0.3). Restart kernel to reload edited modules | | 0 |
| matplotlib | Visualization | Two-moons scatter plot + decision-boundary plot (`scatter`, `c=`, `cmap`, `alpha`) | | 0 |
| pytest | Testing | Engine + nn test suites (10 tests): `pytest.approx`, mutation checks, seeded integration test | | 0 |
| PyTorch | DL framework | Reference autograd for my engine's tests; tensors + training loops; `nn.Sequential`, `nn.Linear`, `optim.SGD`/`Adam`, `CrossEntropyLoss`, `DataLoader`; MNIST 97.38%; CNN (`Conv2d`, `MaxPool2d`) 98.83% as a `.py` script with `torch.save` checkpoints | | 0 |
| CUDA | GPU | CUDA 13.2 build of PyTorch; trained MNIST on the RTX 3050 with `.to(device)` | | 0 |
| ruff | Dev tools | (suggested in PR #1 review: linter/formatter) | | 0 |
| TensorFlow / Keras | DL framework | (skipped in Phase 0: PyTorch is the main framework) | | 0 |
| pandas | Data | Titanic cleaning: `info`, `value_counts`, `groupby`, `astype`, `fillna`, `get_dummies` (one-hot) | | 0 |
| scikit-learn | Classic ML | `train_test_split` (stratify), `LogisticRegression`, `RandomForestClassifier` (`max_depth`), `coef_`, `fetch_openml` | | 0 |
| Weights & Biases | Experiment tracking | | | 1 |
| Hugging Face datasets | Data | | | 1 |
| Hugging Face transformers | Models | | | 2 |
| PEFT / LoRA / QLoRA | Fine-tuning | | | 2 |
| Embeddings + vector DB | RAG | | | 2 |
| LLM APIs + tool calling | Applied LLMs | | | 2 |
| MCP | Applied LLMs | | | 2 |
| Ollama / llama.cpp | Serving | | | 2 |
| FastAPI | Backend | | | 2 |
| Docker | Deployment | | | 2 |
| GitHub Actions | CI | | | 2 |
