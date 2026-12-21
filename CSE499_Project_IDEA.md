# Cost-Aware Expert Caching for Low-Latency MoE Decoding

**CSE499 Project IDEA | Cost-Aware Expert Caching for MoE Decoding**

---

## Slide 1: What This Project Is About

### Overview
- **Target Problem:** Mixture-of-Experts (MoE) LLMs activate only a small subset of experts per token, yet their full expert pool exceeds consumer GPU VRAM.
- **Core Idea:** Build an exact-routing, cost-aware expert-cache runtime for CPU-RAM → GPU-VRAM offloading.
- **Zero Accuracy Loss:** Preserves 100% of original router decisions $S(l,t)$ and generated output.
- **Primary Objective:** Minimize decoding latency (TPOT) and PCIe traffic under a tight, dynamically shrinking 8GB VRAM budget.

### Target Hardware
- **GPU:** RTX 5060 Laptop (8GB VRAM)
- **System RAM:** 16GB Memory
- **Target Model:** OLMoE-1B-7B (64 experts/layer, top-8)

### Research Question
> Under a fixed & shrinking GPU-memory budget, how can an MoE runtime decide which experts to retain, evict, and prefetch to minimize decoding latency without altering model output?

---

## Slide 2: Why Expert Caching & Why Now?

### The MoE Decoding Bottleneck
- **The Memory Paradox:** MoE models have high total parameter capacity but low active compute—yet all expert weights must live in memory.
- **Critical-Path Stalls:** In single-request decoding, one cache miss $S(l,t) \setminus C(l,t)$ stalls token generation while waiting on PCIe. ProMoE showed expert loading occupies 60.4% of decode critical-path time at 50% cache capacity.
- **Shrinking VRAM Budget:** On an 8GB GPU, growing KV caches continuously shrink the available expert-cache headroom mid-generation.

### Why LRU / LFU Fail
- **Reactive Only:** Only fetch after a miss stalls the GPU.
- **Ignores Routing:** Blind to upcoming layer/token patterns.

### Why Aggressive Prefetching Fails
- **PCIe Saturation:** False predictions waste limited bandwidth.
- **Cache Pollution:** Unused prefetches evict actually useful experts.

---

## Slide 3: Key Existing Studies & Research Gap

| Approach / Study | Core Mechanism | Limitation / Research Gap |
| :--- | :--- | :--- |
| **Static / Reactive Offloading** (llama.cpp, vLLM) | Pin hot experts or use LRU/LFU eviction | Reactive misses stall the decode critical path |
| **Trace-Based Prefetching** (MoE-Infinity, ProMoE) | Predict future experts using activation traces | Optimizes hit rate; ignores false-prefetch PCIe cost |
| **Bandwidth-Aware Scheduling** (LayerScope, PreScope, FineMoE) | Cross-layer scheduling & fine-grained caching | Assumes static cache budgets; separate prefetch & eviction rules |
| **Our Work (CSE499)** | **Unified Benefit–Cost Policy** | **Single equation for retention, eviction & prefetching under shrinking VRAM** |

### Key Takeaway
Existing work either ignores false-prefetch PCIe penalties or treats eviction & prefetching separately under fixed VRAM. We unify both as one cost-aware rule.

---

## Slide 4: Architecture & Cost-Aware Cache Policy

### Memory Hierarchy & Decision Rule
- **CPU RAM:** Full quantized expert-weight pool.
- **Async PCIe:** Non-blocking CPU → GPU expert transfers.
- **GPU VRAM:** Dense weights + growing KV cache + expert cache $C(l,t)$.

**Retain or Prefetch Expert $e$ Only When:**
$$\text{benefit}(e) > \text{cost}(e)$$
- $\text{benefit}(e) = P(\text{used soon}) \times \text{expected miss stall}(e)$
- $\text{cost}(e) = \text{transfer}(e) + \text{eviction}(e) + \text{false-prefetch}(e)$

### Evaluation Methodology
1. **Trace Collection:** Instrument OLMoE-1B-7B on RTX 5060 with PyTorch forward hooks to log exact router selections $S(l,t)$ across code, math, and prose.
2. **Hardware Profiling:** Measure real CPU → GPU memcpy latencies and KV cache VRAM growth per token.
3. **Trace-Driven Simulator:** Benchmark Cost-Aware vs. LRU, LFU, Static Hot, and Naive Prefetch across 25%, 50%, and 75% cache budgets.
4. **Key Metrics:** Average & tail TPOT latency, cache hit rate, and total PCIe bytes transferred.

---

## Slide 5: 10-Week Timeline & Next Steps

- **Weeks 1–2 — Setup & Baseline Profiling:** Finalize literature review, configure PyTorch/CUDA on RTX 5060, and measure baseline PCIe memcpy latencies.
- **Weeks 3–4 — Router Trace Collection:** Attach PyTorch forward hooks to OLMoE-1B-7B; collect multi-domain routing traces (code, math, prose).
- **Weeks ? — Simulator & Baselines:** Build trace-driven cache simulator; implement LRU, LFU, Static Hot, and Naive Prefetch baselines.
- **Weeks ? — Cost-Aware Policy:** Implement & tune unified benefit–cost policy; evaluate under fixed and shrinking VRAM budgets.
- **Weeks ? — Prototype & Defense:** Stretch goal: async CUDA stream prototype (`non_blocking=True`) + final report & defense.

## Evidence and scope note

The authoritative evaluation is trace-driven: real OLMoE router traces, measured pinned-memory PCIe latency, fixed and shrinking cache budgets, and comparisons among LRU, LFU, naive prefetch, standard cost-aware, and robust cost-aware policies. A prior synthetic runtime test with hard-coded expert activity is excluded from results. SSD-backed MFlashKV is related work, not an implemented target for this Windows RTX 5060 laptop ([MFlashKV](https://arxiv.org/abs/2612.09588), published 6 December 2026).
