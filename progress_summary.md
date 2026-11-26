# CSE499 Project Progress Summary
**Topic:** Cost-Aware Expert Caching for Low-Latency MoE Decoding  
**Hardware:** RTX 5060 Laptop (8 GB VRAM, 16 GB RAM)

---

## 1. What Is Done
- **Literature & Proposal:** Narrowed the research gap against `ProMoE`, `HybriMoE`, `FineMoE`, and `LayerScope` to focus on **single-GPU, routing-exact offloading** under a **shrinking VRAM budget** with a unit-consistent cost model $V(e,v) > 0$.
- **Presentation Ready:** `CSE499_Project_IDEA.pptx` (and `presentation_update_5_slides.md`) updated for the 10% project update.
- **Hardware Benchmarked (`pcie_benchmark.json`):** Measured real CPU → GPU transfer latency on the RTX 5060:
  - **4 MB expert:** `0.610 ms` (pinned, 6.40 GB/s) vs. `1.646 ms` (unpinned, 2.37 GB/s)
  - **Peak pinned bandwidth:** `10.13 GB/s`
- **Model & Real Traces (`olmoe_traces.json`):** Downloaded `OLMoE-1B-7B-0924` to `D:\hf_cache` and logged real router selections $S(l,t)$ across **64 tokens × 3 domains** (`code`, `math`, `prose`) using PyTorch forward hooks.
- **First Simulator Run (`sim_results.json`):** Benchmarked `LRU` and `LFU` at 50% cache capacity (512 / 1,024 experts):
  - **Code:** `87.9%` hit rate (`LRU`) → `88.7%` (`LFU`), `566.8 ms` total stall
  - **Math:** `75.5%` (`LRU`) → `80.4%` (`LFU`), `979.8 ms` total stall
  - **Prose:** `75.1%` (`LRU`) → `80.4%` (`LFU`), `979.2 ms` total stall

---

## 2. What Is Next
1. **Cross-Layer & Next-Step Prefetching:** Upgrade `cache_simulator.py` so `Naive Prefetch` and `Cost-Aware` ($V(e,v) > 0$) predict layer `l+1` / step `t+1` experts instead of current-step experts.
2. **Shrinking VRAM Experiments:** Test `25%`, `50%`, `75%` cache budgets and shrinking $B_{\text{expert}}(t)$ as the KV cache grows.
3. **Stretch Goal:** Build a small async CUDA stream prototype (`non_blocking=True`) for real end-to-end TPOT validation.
