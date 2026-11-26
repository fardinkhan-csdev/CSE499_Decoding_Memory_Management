# Cost-Aware Predictive Expert Offloading for Low-Latency MoE Decoding
**CSE499A Senior Design Project — Joint Plan**

**Team:**
- MD Samiur Rahman Himal (`2131442641`)
- Sharia sakib (`2021270642`)
- Fardin Khan (`2411265042`)

---

## 1. Project Overview & Core Idea
- **Problem:** Mixture-of-Experts (MoE) LLMs activate only a small subset of experts per token, yet the full expert pool exceeds consumer/free-tier GPU VRAM.
- **Core Idea:** Build a **unified Benefit–Cost expert-cache & prefetching runtime** for CPU-RAM → GPU-VRAM offloading under a **dynamically shrinking VRAM budget** (as the KV cache grows mid-generation).
- **Accuracy Target:** Practical near-lossless execution (**0–1% perplexity/accuracy loss**), trading strict 100% router-exactness for simpler, faster implementation.
- **Primary Objective:** Maximize tokens/sec (minimize TPOT) and cut peak GPU memory while penalizing false prefetches over PCIe.

### Research Question
> Under a tight and dynamically shrinking GPU-memory budget (8GB–16GB), how can an MoE runtime unify retention, eviction, and prefetching into a single cost-aware policy to maximize decoding speed with ≤1% accuracy loss?

---

## 2. Target Hardware & Models
Testing across **both** accessible cloud and consumer hardware so results are practical and reproducible:
- **Cloud GPU (Parallel Team Testing):** Free **Kaggle / Colab T4 (16GB VRAM)** — tested at full **16GB** and **intentionally capped to 8GB** (`torch.cuda.set_per_process_memory_fraction`) to simulate tight VRAM.
- **Consumer Laptop GPU:** **RTX 5060 Laptop (8GB VRAM, 16GB System RAM)** — real-world consumer hardware validation.
- **Target Models:** `OLMoE-1B-7B` (64 experts/layer, top-8) and `Qwen1.5-MoE-A2.7B`.

---

## 3. Unified Benefit–Cost Policy (Core Mechanism)
Unlike prior work that treats eviction and prefetching separately or ignores false-prefetch PCIe overhead, we use a **single unified decision rule**:

$$\text{Retain or Prefetch Expert } e \iff \text{benefit}(e) > \text{cost}(e)$$

- $\text{benefit}(e) = P(\text{used soon}) \times \text{expected miss stall}(e)$
- $\text{cost}(e) = \text{transfer}(e) + \text{eviction}(e) + \text{false-prefetch}(e)$

### Why This Solves the Gap
1. **Shrinking VRAM Awareness:** As the KV cache grows per token, available expert-cache capacity $C(l,t)$ shrinks dynamically; the policy naturally tightens retention/prefetch thresholds.
2. **False-Prefetch Penalty:** Prevents PCIe saturation and cache pollution by charging for wasted transfers.
3. **Async Overlap:** Non-blocking CPU → GPU transfers (`non_blocking=True`) overlap with layer $\ell$ computation.

---

## 4. Evaluation & Metrics
- **Baselines:**
  1. All experts on GPU (upper bound / OOM reference)
  2. On-demand loading (no cache)
  3. Plain LRU cache
- **4 Core Metrics:**
  1. **Peak GPU Memory** (GB)
  2. **Decoding Speed** (Tokens/sec & TPOT latency)
  3. **Cache Hit Rate** (%)
  4. **Perplexity** (targeting **0–1% loss** vs. full-precision/full-GPU baseline)

---

## 5. Execution Timeline (Nov 2026 – Jun 2027)
- **Nov 2026 (DONE):** Literature review; learn MoE decoding and routing.
- **Dec 2026 (STARTING):** Set up `OLMoE-1B-7B` & `Qwen1.5-MoE-A2.7B` on Kaggle T4 (16GB & 8GB-capped) and RTX 5060 (8GB); run baseline offloading and log routing traces.
- **Jan–Feb 2027:** Implement the **unified Benefit–Cost policy** and async PCIe prefetcher; tune for shrinking VRAM and ≤1% perplexity loss.
- **Mar–Apr 2027:** Full experiments and ablations across all 4 metrics on both 8GB and 16GB setups.
- **May–Jun 2027:** Write the paper and target an **A\* venue** + CSE499A defense.
