# Cost-Aware Expert Caching for Low-Latency MoE Decoding on Memory-Constrained GPUs

## Research idea

Mixture-of-Experts (MoE) language models activate only a small subset of experts for each generated token, yet their complete expert-weight pool can exceed the VRAM of consumer GPUs. A common solution is to keep inactive expert weights in CPU memory and load an expert into GPU memory only when the router selects it. However, loading a missing expert during autoregressive decoding places a CPU-to-GPU transfer directly on the critical path, causing high and unpredictable token latency.

This project proposes an **exact-routing, cost-aware expert-cache runtime**. The runtime decides which expert weights to retain in GPU VRAM, which to evict, and which to prefetch from CPU memory. It does not change the learned router, the selected top-k experts, model weights, or generated output.

The central insight is that maximizing raw cache hits is not enough. An aggressive prefetcher can transfer experts that are never used, saturate PCIe bandwidth, and evict useful experts. The runtime should prefetch an expert only when its expected reduction in decoding stall exceeds its expected transfer, eviction, and false-prediction cost.

## Problem statement

For a given MoE layer `l` and decoding step `t`:

- `S(l,t)` is the exact set of experts selected by the model router;
- `C(l,t)` is the set of layer-expert weights currently resident in the GPU cache;
- every expert in `S(l,t) \ C(l,t)` is a cache miss that must be fetched before it can execute.

The GPU cache is limited because VRAM must also hold dense/shared model weights, the KV cache, activations, and CUDA workspaces. A runtime must therefore decide how to spend a fixed expert-cache budget before it knows every future router decision.

## Research question

> Under a fixed GPU-memory budget, how can an MoE inference runtime decide which expert weights to retain, evict, and prefetch so that it minimizes end-to-end decoding latency and CPU-to-GPU transfer traffic while preserving the original router decisions and generated output?

## Hypothesis

> A routing-informed, benefit-cost expert-cache policy will reduce average and tail decoding latency compared with LRU, LFU, static hot-expert caching, and aggressive prefetching at the same VRAM budget, even when it does not achieve the highest raw cache-hit rate.

## Proposed approach

The runtime uses a CPU-RAM-to-GPU-VRAM expert hierarchy:

```text
CPU RAM: complete quantized expert-weight pool
                │
                │ asynchronous CPU → GPU copies
                ▼
GPU VRAM: dense/shared model weights + fixed-size expert cache
                │
                ▼
Router selects the exact experts for execution
```

The cache is indexed by a **layer-expert pair** because expert weights are distinct across transformer layers.

For each candidate expert `e`, the runtime estimates:

\[
\text{benefit}(e) = P(e\text{ used soon}) \times \text{expected miss stall}(e)
\]

\[
\text{cost}(e) = \text{transfer cost}(e) + \text{eviction cost}(e) + \text{false-prefetch cost}(e)
\]

An expert is retained or prefetched only when:

\[
\text{benefit}(e) > \text{cost}(e)
\]

The estimated probability of near-future use combines four interpretable signals:

1. **Temporal reuse:** experts selected in recent decode tokens of the same layer.
2. **Cross-layer affinity:** experts in later layers associated with current earlier-layer routes.
3. **Prefill evidence:** expert routes observed while processing the user prompt.
4. **Workload profile:** expert popularity for code, mathematical reasoning, or conversational prose.

When cache capacity is needed, the policy evicts the resident expert with the lowest expected future value instead of always evicting the least recently used expert.

## Why this is needed

Existing expert caches commonly use static popularity, LRU, LFU, or a predictor that aggressively prefetches likely experts. These strategies do not directly model the harm from an incorrect prefetch. On a constrained GPU, a wrong prefetch has three consequences: it consumes transfer bandwidth, occupies scarce VRAM, and may evict an expert that would otherwise produce a cache hit.

The proposed policy treats prefetching as a decision under cost and uncertainty. It aims to answer when a prediction is valuable enough to act on.

## Evaluation plan

### Hardware

- NVIDIA RTX 5060 Laptop GPU with 8 GB VRAM
- 16 GB system RAM
- Windows

### Models

- **OLMoE-1B-7B** for router instrumentation, trace collection, and correctness validation. It has 64 experts per layer and top-8 routing.
- **Qwen1.5-MoE-A2.7B** for a real hybrid-memory stress test. It has 14.3B total parameters and 2.7B active parameters, so its 4-bit weights and runtime state do not comfortably fit in 8 GB VRAM.

### Baselines

1. On-demand loading with no retained expert cache.
2. Static globally frequent experts.
3. Least Recently Used cache.
4. Least Frequently Used cache.
5. Previous-token temporal prefetching.
6. Cross-layer expert prefetching.
7. Oracle future-routing cache as a non-deployable upper bound.
8. Proposed benefit-cost cache policy.

All policies will use the same expert-cache byte budget, quantization format, prompts, generation settings, and runtime configuration.

### Workloads

The evaluation will use held-out prompts from four categories:

- code generation;
- mathematical reasoning;
- general prose and question answering;
- mixed conversational workloads.

Route profiles will be learned from separate development prompts to prevent a policy from seeing the evaluation routing sequence in advance.

### Measurements

The study will measure:

- expert-cache hit rate, per layer and overall;
- CPU-to-GPU expert-transfer bytes;
- useful and wasted prefetched bytes;
- prefetch precision and recall;
- average, p50, p95, and p99 decode-token latency;
- tokens per second;
- time spent stalled on expert loads;
- cache evictions and their reasons;
- predictor overhead;
- GPU VRAM, system RAM, GPU power, clocks, and temperature;
- generated-token equality against a fully resident reference where feasible.

## Expected outcomes

The expected result is not merely a higher cache-hit rate. The expected result is a policy that reduces **critical-path transfer stalls** and improves p95 decoding latency by avoiding low-value prefetches.

The analysis will identify:

- cache sizes where prediction becomes useful;
- workloads with sufficient routing locality for effective caching;
- layers where cache capacity has the highest value;
- cases where LRU is enough;
- cases where prefetching harms performance because of inaccurate predictions.

## Contribution

This work contributes a practical, exact-routing framework for MoE decoding under a strict consumer-GPU memory budget. Its contribution is not the general concept of expert caching or prefetching, which prior systems have already established. Instead, it provides:

1. a cost-aware decision rule for expert retention, eviction, and prefetching;
2. a real 8 GB laptop-GPU evaluation that includes transfer overhead, tail latency, and power behavior;
3. evidence about when predictive expert caching helps and when false prefetches make it worse;
4. a reproducible trace and benchmark methodology for memory-constrained MoE decoding.

## Related work

- [Mixtral-Offloading](https://arxiv.org/abs/2312.17238) introduced consumer-hardware MoE offloading with LRU expert caching and speculative loading.
- [MoE-Infinity](https://arxiv.org/abs/2401.14361) uses request-level expert traces for caching and prefetching.
- [Fiddler](https://arxiv.org/abs/2402.07033) uses CPU computation for cold experts to avoid moving their weight matrices to the GPU.
- [ProMoE](https://arxiv.org/abs/2410.22134) uses learned proactive expert caching and introduces a metric that considers prediction usefulness, not only accuracy.
- [AdapMoE](https://arxiv.org/abs/2408.10284) uses cross-layer prediction and nonuniform cache allocation.
- [DoMoE](https://ijcai.org/proceedings/2026/657) studies domain-aware semantic expert prediction under offloading.
- [Bevy](https://arxiv.org/abs/2611.04794) shows that inaccurate prefetching may harm a cached system, motivating an explicit benefit-cost decision.
