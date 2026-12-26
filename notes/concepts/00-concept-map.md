# Concept Map

Every concept in the roadmap. Faded links = notes I haven't written yet. Clicking one creates the note.
Goal: by graduation, no faded links left.

## The big picture
- [[AI vs ML vs Deep Learning vs LLMs]]

## Phase 0: How learning works
- [[Derivatives]] → [[Chain Rule]]
- [[Floating-Point Precision]]
- [[Vectors and Dot Products]] → [[Matrix Multiplication]]
- [[Model Parameters (Weights)]]
- [[Loss Function]] · [[Cross-Entropy Loss]]
- [[Train and Test Data]]
- [[Gradient Descent]] · [[Learning Rate]] · [[Training Loop]]
- [[Backpropagation]]
- [[Autograd]] · [[Computation Graph]]
- [[Neural Network (MLP)]] · [[Activation Functions]] · [[Decision Boundary]]
- [[Overfitting and Validation Data]] · [[Data Leakage]]
- [[Classic ML with scikit-learn]]

## Frameworks
- [[Tensors]]
- [[GPUs and CUDA]]
- [[PyTorch]]
- [[TensorFlow and Keras]]
- [[CNNs]]

## Phase 1: Inside an LLM
- [[Language Modeling (Next-Token Prediction)]]
- [[Tokenization and BPE]]
- [[Embeddings]] → [[MLP Language Model]] · [[Weight Initialization]]
- [[Self-Attention (Q, K, V)]] → [[Multi-Head Attention]]
- [[Residual Connections]] · [[LayerNorm]]
- [[Transformer]]
- [[Pretraining]]
- [[Context Window]] · [[Sampling and Temperature]]

## Phase 1.5: Making it efficient
- [[Scaling Laws]]
- [[KV Cache]]
- [[Quantization]]
- [[Positional Encodings (Learned vs RoPE)]]
- [[Mixture of Experts]]

## Phase 2: Building with LLMs
- [[Open-Weights vs Closed Models]] · [[Hugging Face]]
- [[Fine-Tuning]] → [[LoRA and QLoRA]]
- [[LLM APIs]] · [[Prompt Engineering]]
- [[RAG]] → [[Chunking]] · [[Vector Databases]] · [[Hybrid Search]] · [[Reranking]]
- [[Tool Calling and Agents]]
- [[MCP]]
- [[Evals]] · [[LLM-as-Judge]]

## Engineering skills
- [[Git Workflow]] · [[Testing with pytest]]

## Shipping
- [[Experiment Tracking (W&B)]]
- [[FastAPI]] · [[Docker]] · [[CI with GitHub Actions]]
