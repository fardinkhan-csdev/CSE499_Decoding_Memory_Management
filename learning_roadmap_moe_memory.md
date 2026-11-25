# From Matrix Multiplication to MoE Expert Caching

## Purpose

This is a learning sequence for understanding and eventually researching **memory management for Mixture-of-Experts language-model decoding**. It assumes basic matrix multiplication and introductory differentiation, but no prior AI, deep learning, GPU, or systems background.

The final goal is to understand this research question:

> How should a computer with limited GPU memory decide which MoE expert weights to keep on the GPU, remove, or load early so that text generation is fast?

---

## Part I — Mathematical and programming foundations

### 1. Refresh the mathematics you need

1. Scalars, vectors, matrices, and tensors
2. Matrix multiplication as a sequence of weighted sums
3. Shapes and dimensions: why `(m × n)(n × p) = (m × p)`
4. Dot products, norms, cosine similarity, and distance
5. Matrix transposes and broadcasting
6. Probability basics: distributions, conditional probability, expectation
7. Softmax: turning scores into probabilities
8. Entropy: measuring uncertainty in a probability distribution
9. Derivatives, partial derivatives, and the chain rule
10. Gradients and gradient descent

**Checkpoint:** Explain why a neural-network layer is mostly matrix multiplication followed by a nonlinear function.

### 2. Learn the practical programming tools

1. Python basics needed for scientific computing
2. NumPy arrays and vectorized computation
3. Reading and plotting experiment data with pandas and matplotlib
4. Python environments, packages, and reproducible scripts
5. Command line basics on Windows
6. Git basics: clone, status, commit, branches, and `.gitignore`

**Checkpoint:** Write a Python program that multiplies matrices, records its running time, and plots results for several matrix sizes.

---

## Part II — How neural networks learn

### 3. Neural-network basics

1. What a machine-learning model is
2. Inputs, outputs, parameters, and predictions
3. Linear regression as the smallest learnable model
4. Loss functions: measuring prediction error
5. Forward pass: producing a prediction
6. Backward pass: calculating parameter gradients
7. Gradient descent and learning rate
8. Activation functions: ReLU, sigmoid, GELU, SiLU
9. Training, validation, and test sets
10. Overfitting, underfitting, regularization, and generalization

### 4. PyTorch fundamentals

1. Tensors, tensor shapes, and tensor dtypes
2. CPU tensors versus CUDA tensors
3. Autograd: automatic differentiation
4. `nn.Module`, parameters, and optimizers
5. Training loop versus inference loop
6. `model.train()`, `model.eval()`, `torch.no_grad()`, and `torch.inference_mode()`
7. Saving and loading model weights
8. Profiling tensor time and memory

**Checkpoint:** Train a small classifier in PyTorch and explain every object in its training loop.

---

## Part III — Language models and Transformers

### 5. Language-model basics

1. What language modeling means: predicting the next token
2. Tokens and tokenizers
3. Vocabulary, token IDs, embeddings, and embedding matrices
4. Logits, softmax, and next-token probabilities
5. Greedy decoding, temperature, top-k sampling, and top-p sampling
6. Prompt, context, completion, and context window
7. Prefill versus decode

### 6. The Transformer architecture

1. Why recurrent models were replaced by Transformers
2. Token embeddings and positional information
3. Query, key, and value vectors
4. Scaled dot-product attention
5. Self-attention versus cross-attention
6. Multi-head attention
7. Attention output projection
8. Feed-forward network (FFN / MLP)
9. Residual connections
10. Layer normalization / RMSNorm
11. A complete decoder-only Transformer block
12. Stacking blocks into a language model

**Checkpoint:** Draw the data flow for generating one token with a decoder-only Transformer.

### 7. Why inference needs memory

1. Model weights: fixed parameters loaded for inference
2. Activations: temporary intermediate results
3. The Key-Value (KV) cache
4. Why the KV cache avoids recomputing prior tokens
5. Why KV cache grows with sequence length
6. Memory used during prefill versus memory used during decode
7. Batch size and concurrent requests
8. Memory fragmentation and allocator-reserved memory
9. The difference between `allocated`, `reserved`, and total GPU memory

**Checkpoint:** Calculate the approximate KV-cache size for a toy Transformer from layer count, attention heads, head dimension, dtype, and sequence length.

---

## Part IV — Hardware and systems foundations

### 8. How CPUs, GPUs, RAM, and VRAM work

1. CPU versus GPU: latency, throughput, and parallelism
2. System RAM versus GPU VRAM
3. PCIe: the CPU-to-GPU connection
4. Why moving data can be slower than computing on it
5. GPU kernels, streams, synchronization, and asynchronous work
6. Memory bandwidth versus compute throughput
7. Pinned CPU memory and DMA transfers
8. NVMe SSDs as a slower storage tier
9. Memory hierarchy: registers, cache, VRAM, RAM, SSD
10. Laptop constraints: thermal throttling, power limits, and shared system resources

### 9. GPU programming concepts for AI

1. CUDA at a conceptual level
2. CUDA kernels and tensor operations
3. Asynchronous copies and CUDA streams
4. Synchronization points and why timing is difficult
5. GPU utilization and idle time
6. Profiling with PyTorch and NVIDIA tools
7. Measuring per-token latency correctly
8. Mean, median, p95, and p99 latency

**Checkpoint:** Explain why a GPU can be idle even when a model has work left to do.

### 10. Model compression and memory reduction

1. Floating-point formats: FP32, FP16, BF16, FP8
2. Integer quantization: INT8, INT4, and lower-bit formats
3. Weight quantization versus activation quantization
4. Weight quantization versus KV-cache quantization
5. Quantization error and quality measurement
6. Mixed-precision inference
7. Pruning and sparsity
8. Why quantization reduces transfer cost as well as VRAM use

---

## Part V — Mixture-of-Experts models

### 11. The MoE architecture

1. Why dense feed-forward layers are expensive
2. Replacing one FFN with many experts
3. The router or gate network
4. Router logits, softmax scores, top-k selection, and gate weights
5. Token-choice routing
6. Expert outputs and weighted combination
7. Active parameters versus total parameters
8. Shared experts and routed experts
9. Expert specialization
10. Load balancing during training
11. Expert co-activation and expert popularity

### 12. MoE inference behavior

1. What happens at one MoE layer during decode
2. Why each token can select a different expert set
3. Expert routing across layers
4. Expert routing across consecutive tokens
5. Domain effects: code, math, and prose
6. Prefill routes versus decode routes
7. Expert locality and routing consistency
8. Why sparse compute does not automatically mean low memory use

**Checkpoint:** Explain the difference between a model with 2B active parameters and 16B total parameters.

---

## Part VI — The MoE expert-memory problem

### 13. Expert offloading

1. Full-GPU execution: all experts in VRAM
2. CPU/GPU offloading: experts in RAM, selected experts copied to VRAM
3. SSD/RAM/GPU three-tier offloading
4. Static placement of frequently used experts
5. Reactive loading after the router makes a selection
6. Why a reactive cache miss stalls decoding
7. Executing cold experts on the CPU instead of moving their weights
8. Exact routing versus approximate routing or expert substitution

### 14. Expert caches

1. What an expert cache stores
2. Why the cache key is a **layer-expert pair**
3. Cache capacity measured in bytes, slots, or experts
4. Cache hit, cache miss, and cache-hit rate
5. Cache warm-up and cold-start behavior
6. LRU: Least Recently Used
7. LFU: Least Frequently Used
8. Static hot-expert cache
9. Per-layer cache allocation
10. Oracle cache: knowing future expert selections
11. Why cache-hit rate alone is not the final goal

### 15. Expert prefetching

1. What prefetching means
2. Same-layer routing arrives too late for same-layer prefetch
3. Temporal prediction from previous-token routes
4. Cross-layer prediction from current earlier-layer routes
5. Using prefill routes to initialize a decode cache
6. Domain-aware expert prediction
7. Prediction precision, recall, and confidence
8. False prefetches: wasted bandwidth, wasted VRAM, harmful evictions
9. Transfer overlap: copying one expert while the GPU computes another
10. Prefetch distance and why a longer look-ahead can be worse

### 16. Cost-aware expert caching: the proposed research idea

1. The real objective: minimize end-to-end decode latency
2. Critical-path expert-load stalls
3. Predicting the probability an expert will be used soon
4. Estimating miss cost, transfer cost, and eviction cost
5. Benefit-cost decision rule
6. Choosing which expert to retain
7. Choosing which expert to evict
8. Choosing which expert to prefetch
9. Selective prefetching versus aggressive prefetching
10. Why fewer cache misses may still produce slower decoding

**Checkpoint:** Explain why an expert cache with a lower hit rate can sometimes have lower p95 token latency.

---

## Part VII — Research method and implementation

### 17. Reading MoE systems papers

1. How to read an abstract, introduction, method, and evaluation section
2. Separating a paper's claim from its evidence
3. Identifying hardware, model, precision, and batch-size assumptions
4. Understanding baselines and whether comparisons are fair
5. Identifying whether routing is exact or modified
6. Reading plots: latency, throughput, cache hit rate, and ablations
7. Tracking limitations and threats to validity

### 18. Build the measurement harness

1. Install and verify GPU software
2. Run a fully resident MoE baseline
3. Load a model in quantized form
4. Log router selections with hooks or runtime instrumentation
5. Log GPU allocated and reserved memory
6. Log GPU utilization, power, clocks, and temperature
7. Log host RAM and CPU-to-GPU transfer time
8. Timestamp each decode token
9. Save reproducible traces as CSV or Parquet
10. Establish deterministic generation for fair comparisons

### 19. Analyze routing traces before building a runtime

1. Build a route-trace schema
2. Count expert frequency by layer
3. Measure temporal reuse at 1, 2, 4, 8, and 16-token horizons
4. Compute cross-layer conditional probabilities
5. Compare routing behavior by workload domain
6. Simulate LRU, LFU, static, and oracle caches
7. Plot cache budget versus hit rate
8. Estimate transferred bytes and miss cost
9. Decide whether routing locality is sufficient to justify prefetching

### 20. Implement and evaluate the runtime

1. Define a fixed VRAM budget for expert slots
2. Build CPU-resident expert backing storage
3. Implement on-demand loading
4. Implement LRU and LFU baselines
5. Add asynchronous transfer streams
6. Implement temporal and cross-layer predictors
7. Implement the benefit-cost policy
8. Verify that every router-selected expert executes
9. Compare generated tokens with a full-resident reference
10. Evaluate cold cache and warm cache separately

### 21. Design a credible experiment

1. State the research question and hypothesis before testing
2. Select models: development model and stress-test model
3. Select cache budgets
4. Select prompt and generation lengths
5. Select code, math, prose, and mixed workloads
6. Keep policies under identical byte budgets
7. Use held-out workloads for evaluation
8. Repeat trials and report variance
9. Report p50, p95, and p99, not only averages
10. Explain negative results honestly

### 22. Write the paper

1. Title and abstract
2. Introduction and motivation
3. Background: Transformer, MoE, and memory hierarchy
4. Problem formulation
5. Related work
6. System design
7. Experimental methodology
8. Results and ablation studies
9. Limitations
10. Conclusion and future work

---

## Suggested study order

| Stage | Chapters | Outcome |
|---|---|---|
| Foundation | 1–4 | Understand and implement a small neural network. |
| LLM foundation | 5–7 | Understand token generation, Transformers, and KV cache. |
| Systems foundation | 8–10 | Understand GPU memory, transfers, profiling, and quantization. |
| MoE foundation | 11–12 | Understand routers, experts, and routing traces. |
| Research topic | 13–16 | Understand expert offloading, caching, prefetching, and the research idea. |
| Research execution | 17–22 | Build, measure, analyze, and write the project. |

## Minimum knowledge before starting implementation

Before coding the research runtime, you should comfortably be able to explain:

1. A Transformer decode step and why it uses a KV cache.
2. An MoE router, top-k expert selection, and active versus total parameters.
3. Why an expert-cache miss can stall the GPU.
4. The difference between LRU, LFU, prefetching, and an oracle cache.
5. Why a false prefetch can make performance worse.
6. The difference between cache-hit rate and end-to-end token latency.
7. Why exact routing is important for a fair systems comparison.
