# Project Progress & Final RTX 5060 Results

**Project:** Cost-Aware Predictive Expert Offloading for Low-Latency MoE Decoding (CSE499A)  
**Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, 16 GB RAM)  
**Model:** `allenai/OLMoE-1B-7B-0924` (16 layers × 64 experts, top-8)  
**Last Updated:** 2026-12-16

---

## 1. Completed Work

1. **Concrete 4-Stage + 2-Layer Lookahead Architecture:**
   - Documented in [CSE499_Joint_Project_Plan.md](CSE499_Joint_Project_Plan.md) and Slide 4 of [CSE499_Joint_Project_Plan.pptx](CSE499_Joint_Project_Plan.pptx).
   - **Predictor:** 2-layer lookahead Markov transition table $P(e_{\ell+d} \mid S_\ell)$ for $d \in \{1, 2\}$.
   - **Prefetcher:** Time-equivalent net value $V_{\text{prefetch}}(e) > 0$ (in ms) on an async CUDA copy stream (`non_blocking=True`).
   - **Expert Cache:** Shrinking VRAM budget $B_{\text{expert}}(t) = V_{\text{total}} - V_{\text{dense}} - V_{\text{KV}}(t)$ with $V_{\text{retain}}(v)$ (frequency + recency) eviction.

2. **Hardware Profiling (`results/pcie_benchmark.json`, `results/kv_cache_growth.json`):**
   - Pinned CPU → GPU PCIe transfer: **0.6101 ms** per 4 MB expert.
   - KV cache growth (`float16`): **124.0 KB/token**.

3. **Standard Research Benchmarks ([scripts/run_real_benchmarks.py](scripts/run_real_benchmarks.py) → `results/real_benchmark_results.json`):**
   - Evaluated `OLMoE-1B-7B-0924` at 50% cache budget (64 decode steps) across **HumanEval**, **WikiText-2**, and **GSM8K**:
     - **HumanEval (Code):** `cost_aware` **81.6%** (920.0 ms, **0** FP) vs. `lru` 78.5%, `lfu` 80.8%, `naive_prefetch` 77.1% (354 FP).
     - **WikiText-2 (Prose, PPL 14.51):** `cost_aware` **76.3%** (1183.6 ms, **0** FP) vs. `lru` 73.5%, `lfu` 75.4%, `naive_prefetch` 71.6% (408 FP).
     - **GSM8K (Math):** `cost_aware` **72.2%** (1389.8 ms, **16** FP) vs. `lru` 68.3%, `lfu` 71.2%, `naive_prefetch` 67.2% (452 FP).

4. **Budget & Shrinking-VRAM Sweep ([scripts/cache_simulator.py](scripts/cache_simulator.py) → `results/sim_results.json`):**
   - `cost_aware` beats `lru`, `lfu`, and `naive_prefetch` across **25%, 50%, 75% fixed** and **50% shrinking VRAM**:
     - **25% Fixed:** `code` **71.8%**, `math` **61.1%**, `prose` **55.0%**.
     - **50% Fixed:** `code` **89.4%**, `math` **81.2%**, `prose` **81.5%** (0–5 false prefetches vs. 231–487 for `naive_prefetch`).
     - **75% Fixed:** `code` **92.2%**, `math` **91.0%**, `prose` **90.0%**.
     - **50% Shrinking VRAM (`shrink=0.5/step`):** `code` **88.8%**, `math` **80.4%**, `prose` **80.4%**.

4. **Minimax vs. Standard Cost-Aware Comparison (`cost_aware_minimax` vs. `cost_aware`):**
   - `cost_aware_minimax` uses a distributionally robust lower bound on hit probability ($P_{\text{low}} = \max(0, P(e) - 0.15)$) and worst-case victim regret ($1.5\times$ victim reuse).
   - **Real Benchmarks (`results/real_benchmark_results.json`):**
     - **25% Fixed (`cap=256`):**
       - `wikitext2`: `52.8%` vs `52.9%` hit rate | `2356.8 ms` vs `2351.9 ms` stall | **2 vs 24** false prefetches.
       - `gsm8k`: `46.9%` vs `47.1%` hit rate | `2653.3 ms` vs `2641.7 ms` stall | **39 vs 69** false prefetches.
       - `humaneval`: `63.3%` vs `63.3%` hit rate | `1834.6 ms` vs `1833.3 ms` stall | **2 vs 4** false prefetches.
     - **50% Fixed (`cap=512`):** `gsm8k` false prefetches **10 vs 16** (`72.1%` vs `72.2%` hit rate); `wikitext2` & `humaneval` both **0** FP.
     - **50% Shrinking VRAM (`shrink=0.5/step`):** `gsm8k` false prefetches **10 vs 16** (`70.7%` vs `70.7%` hit rate).
   - **Simulator Sweep (`results/sim_results.json`):**
     - At **25% Fixed (`prose`)**: `cost_aware_minimax` cuts false prefetches by **55%** (**21 vs 47**) and PCIe traffic by `104 MB` (`15152.0` vs `15256.0 MB`) with `54.9%` vs `55.0%` hit rate.

### Evidence boundary

Only the router-trace benchmarks in `results/real_benchmark_results.json` and the budget sweeps in `results/sim_results.json` are research evidence. The earlier async runtime prototype used a hard-coded synthetic expert pattern rather than replaying the real router traces; it has been removed from the active project and its numbers should not be used in the report or presentation.

The project targets CPU-RAM → GPU-VRAM expert offloading on the RTX 5060 laptop. SSD-backed MFlashKV is external related work, not an implemented or evaluated laptop system here. See [MFlashKV](https://arxiv.org/abs/2612.09588), published 6 December 2026, for that separate design.

---

## 2. Remaining (Team / Kaggle)
- Run `Qwen1.5-MoE-A2.7B` and 16 GB T4 experiments on Kaggle (team portion).
- Compile final plots/tables for the CSE499A paper and defense.
