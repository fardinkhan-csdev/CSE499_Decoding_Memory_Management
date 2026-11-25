# CSE499 Project Update Presentation (5 Slides)
**Topic:** Cost-Aware Expert Caching for Low-Latency MoE Decoding on Memory-Constrained GPUs  
**Weight:** 10% of Total Grade | **Format:** 5 Slides

---

## Slide 1: Project Overview
**Title:** Cost-Aware Expert Caching for Low-Latency MoE Decoding

### On-Slide Content
- **Target Problem:** Mixture-of-Experts (MoE) LLMs activate only a small subset of experts per token, but their full expert pool exceeds consumer GPU VRAM.
- **Core Idea:** Build an **exact-routing, cost-aware expert-cache runtime** for CPU-RAM → GPU-VRAM offloading.
- **Key Constraint:** Preserves 100% of original router decisions $S(l,t)$ and generated output (zero accuracy loss).
- **Primary Objective:** Minimize decoding latency (TPOT) and PCIe transfer traffic under a tight, dynamically shrinking VRAM budget (8GB RTX 5060).

> **Speaker Notes:**  
> "Our project focuses on speeding up Mixture-of-Experts LLM decoding on consumer hardware. Because all experts don't fit in 8GB VRAM, missing experts must be fetched from CPU RAM over PCIe, stalling generation. We are designing a cost-aware cache policy that decides what to keep, evict, and prefetch without changing the model's output."

---

## Slide 2: Motivation
**Title:** Why Expert Caching & Why Now?

### On-Slide Content
- **The MoE Memory Paradox:** High parameter capacity, low active compute—yet all expert weights must reside in memory.
- **Critical-Path Stalls:** In single-request decoding, one cache miss ($S(l,t) \setminus C(l,t)$) stalls token generation while waiting on PCIe transfers (ProMoE showed loading takes **60.4%** of decode critical-path time at 50% cache capacity).
- **Why Naive Caching Fails:**
  - **LRU/LFU** are reactive—they only fetch *after* a miss stalls the GPU.
  - **Aggressive prefetching** wastes PCIe bandwidth on false predictions and evicts useful experts.
- **Consumer GPU Reality:** On an 8GB GPU, growing KV caches shrink the available expert-cache budget mid-generation.

> **Speaker Notes:**  
> "MoE models are the standard for frontier open-weight LLMs, but consumer GPUs hit a memory wall. Standard LRU caching is reactive, while aggressive prefetching saturates PCIe with unused experts. We need a policy that weighs the actual benefit of a prefetch against its transfer and eviction cost."

---

## Slide 3: Related Work
**Title:** Key Existing Studies & Research Gap

### On-Slide Content
| Approach / Paper | Core Idea | Limitation / Gap |
|---|---|---|
| **Static / Reactive Offloading** (`llama.cpp`, `vLLM`) | Pin hot experts or use LRU/LFU eviction | Reactive misses stall decode critical path |
| **Trace-Based Prefetching** (*MoE-Infinity*, *ProMoE*) | Predict future experts using activation traces | Focuses on hit rate; ignores false-prefetch PCIe cost |
| **Bandwidth-Aware Scheduling** (*LayerScope*, *PreScope*, *FineMoE*) | Cross-layer scheduling & fine-grained caching | Assumes static cache budgets; separate prefetch/eviction rules |
| **Our Work (CSE499)** | **Unified Benefit–Cost Policy** | **Single equation for retention, eviction, and prefetching under shrinking VRAM** |

> **Speaker Notes:**  
> "Existing systems either rely on reactive LRU caching or use separate heuristics for prefetching and eviction. Recent 2025–2026 works like LayerScope and FineMoE address PCIe contention, but they don't unify retention, eviction, and prefetching into a single cost-aware rule—nor do they model shrinking VRAM as the KV cache grows."

---

## Slide 4: System Design & Methodology
**Title:** Architecture & Cost-Aware Cache Policy

### On-Slide Content
- **Memory Hierarchy:** CPU RAM (full quantized expert pool) $\xrightarrow{\text{async PCIe}}$ GPU VRAM (dense weights + KV cache + expert cache $C(l,t)$).
- **Unified Decision Rule:** Retain or prefetch expert $e$ only when:
  $$\text{benefit}(e) > \text{cost}(e)$$
  - $\text{benefit}(e) = P(e\text{ used soon}) \times \text{expected miss stall}(e)$
  - $\text{cost}(e) = \text{transfer cost}(e) + \text{eviction cost}(e) + \text{false-prefetch cost}(e)$
- **Evaluation Methodology:**
  1. **Trace Collection:** Instrument `OLMoE-1B-7B` on RTX 5060 (8GB VRAM / 16GB RAM) to log exact router selections $S(l,t)$ and real PCIe transfer times.
  2. **Trace-Driven Simulator:** Benchmark `Cost-Aware` vs. `LRU`, `LFU`, `Static Hot`, and `Naive Prefetch` across cache budgets (25%, 50%, 75%).
  3. **Metrics:** Average/tail token latency (TPOT), cache hit rate, and total PCIe bytes transferred.

> **Speaker Notes:**  
> "Our system keeps exact routing intact. We instrument OLMoE-1B-7B to collect real routing traces and measure actual CPU-to-GPU transfer latencies on our RTX 5060. Then we evaluate our unified benefit-cost policy against LRU, LFU, and naive prefetching in a trace-driven simulator."

---

## Slide 5: Execution Plan
**Title:** Timeline & Next Steps

### On-Slide Content
- **Weeks 1–2 (Current):** Finalize literature review, set up PyTorch/CUDA environment, and profile baseline `OLMoE-1B-7B` PCIe transfer latencies.
- **Weeks 3–4:** Implement router forward hooks to collect multi-domain routing traces (code, math, prose).
- **Weeks 5–6:** Build trace-driven cache simulator with baselines (`LRU`, `LFU`, `Static Hot`, `Naive Prefetch`).
- **Weeks 7–8:** Implement and tune the `Cost-Aware` policy; evaluate under fixed and shrinking VRAM budgets.
- **Weeks 9–10:** Stretch goal—async CUDA stream prototype (`non_blocking=True`) + final report and defense.

> **Speaker Notes:**  
> "Right now we are finishing setup and baseline PCIe profiling. Over the next few weeks we will collect routing traces from OLMoE-1B-7B, build our trace-driven simulator with all four baselines, and then evaluate our cost-aware policy."
