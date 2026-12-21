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

## 3. System Architecture & Unified Benefit–Cost Policy
Our runtime integrates a **4-stage execution pipeline** where every decision is expressed in **time-equivalent units (ms)** under a dynamically shrinking VRAM budget:

1. **Decode Step (Layer $\ell$ on GPU):** Executes attention + MoE layer $\ell$ using cached experts in GPU VRAM. On a miss, falls back to a synchronous copy from pinned CPU RAM (`pin_memory=True`) and records miss stall $T_{\text{stall}}$. Emits hidden state $h_\ell$ and router selection $S_\ell$.
2. **Predictor (2-Layer Lookahead):** Uses either a zero-compute cross-layer transition table $P(e_{\ell+d} \mid S_\ell)$ (built from routing traces, with $d \in \{1, 2\}$) or a tiny 1-layer linear probe $W_\ell h_\ell$ to output calibrated probabilities $P(e)$ for top-$K$ candidate experts up to **2 layers ahead ($\ell+2$)**, doubling the compute window available to hide PCIe transfers.
3. **Prefetcher (Benefit–Cost Filtered, Async CUDA Stream):** Evaluates net prefetch value in **ms** for each candidate expert $e$ not in VRAM:
   $$V_{\text{prefetch}}(e) = P(e) \cdot T_{\text{stall}} - T_{\text{unhidden}} - \lambda_w (1 - P(e)) \cdot T_{\text{xfer}}$$
   where $T_{\text{unhidden}} = \max(0,\, T_{\text{xfer}} - \sum_{i=\ell}^{\ell+d-1} T_{\text{compute}}(i))$ is PCIe time not hidden behind the $d$-layer compute window, and $\lambda_w (1 - P(e)) T_{\text{xfer}}$ penalizes wasted PCIe bandwidth. Only experts with $V_{\text{prefetch}}(e) > 0$ are queued onto an async CUDA copy stream (`non_blocking=True`), capped by the lookahead compute window.
4. **Expert Cache (Dynamic Budget & Regret Eviction):** At decode step $t$, available expert-cache VRAM shrinks as the KV cache grows:
   $$B_{\text{expert}}(t) = V_{\text{total}} - V_{\text{dense}} - V_{\text{KV}}(t)$$
   Each cached expert $v$ has retention value $V_{\text{retain}}(v) = P_{\text{use}}(v) \cdot T_{\text{stall}}$. When $V_{\text{KV}}(t)$ shrinks $B_{\text{expert}}(t)$ or a new expert $e$ needs space, the lowest-$V_{\text{retain}}(v)$ expert is evicted—and a prefetched expert $e$ is admitted only if $V_{\text{prefetch}}(e) > V_{\text{retain}}(v)$.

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

## 6. Scope boundary and evidence policy

This project evaluates CPU-RAM → GPU-VRAM expert offloading on the RTX 5060 laptop. SSD-backed MFlashKV is external related work, not part of the implemented system or laptop evaluation; its design is tied to MiniMax-M4 and specialized GPU-initiated storage paths ([MFlashKV](https://arxiv.org/abs/2612.09588), published 6 December 2026).

Only the router-trace benchmarks and budget sweeps generated by `scripts/run_real_benchmarks.py` and `scripts/cache_simulator.py` are reported as project evidence. A previous synthetic runtime sanity test used hard-coded active experts and has been removed from the active workflow.
