# MoE Decoding Memory Management: Literature Review and Research Position

**Scope:** MoE expert-weight memory management during autoregressive decoding: expert placement, CPU/GPU offloading, GPU expert caches, eviction, predictive prefetching, precision adaptation, and CPU/GPU cooperative execution.

**Time window:** November 2022 to November 2026.

**Out of scope except as a constraint:** generic KV-cache compression, pruning, and paging. KV cache matters because it reduces VRAM available to the expert cache, but this review concerns the memory hierarchy for MoE **expert weights**.

---

## 1. The problem in precise terms

An MoE layer has `N` expert feed-forward networks but routes each token to only `k` of them. The model is computationally sparse but its full expert pool is large. On a memory-constrained device, all experts cannot remain in GPU VRAM.

For layer `l` and decoding step `t`:

- `S(l,t)` is the exact top-k expert set selected by the learned router;
- `C(l,t)` is the set of layer-expert weights currently resident in GPU VRAM;
- a member of `S(l,t) \ C(l,t)` is an expert-cache miss.

An exact runtime must fetch every missing selected expert before executing it. The fetch is usually CPU RAM → GPU VRAM across PCIe; for very large models it may be SSD → RAM → GPU. In single-request decoding, the GPU can be idle while a cache miss is serviced. The central objective is therefore to maximize useful expert residency and overlap unavoidable transfers with computation.

This is distinct from changing the learned router. An **exact cache runtime** leaves `S(l,t)` unchanged and only moves weights. A **cache-aware routing** method may choose a different expert because it is resident, trading model fidelity or quality for speed.

---

## 2. Why decoding is the hard phase

Prefill processes many prompt tokens at once. A large part of the expert pool can be activated in one pass, so cache locality may be low and prefetching can cause thrashing. Decode processes one token at a time. Its sparse expert choice gives a cache policy a chance to exploit temporal reuse, but one cache miss can block the token's critical path.

ProMoE measured this sharply: with 50% of experts cached for DeepSeek-MoE, loading occupied 60.4% of decode critical-path time, while its prefill figure was 82.7%. The same paper also found that simple prefetching can hurt prefill because nearly all experts are used and the cache set is merely replaced. [ProMoE](https://arxiv.org/abs/2410.22134)

The runtime has a timing limitation:

1. the current layer's gate must run before the exact current-layer expert set is known;
2. therefore, a same-layer fetch triggered by that gate is reactive and may stall;
3. useful look-ahead comes from the previous token in the same layer, a current earlier layer predicting later layers, a learned predictor, or concurrent requests that expose future routes early.

---

## 3. Memory hierarchy and design choices

```text
SSD (optional): full model / cold experts
        ↓
CPU DRAM: backing store for experts, preferably pinned for transfers
        ↓
GPU VRAM: dense/shared weights + KV cache + fixed-size expert slot cache
        ↓
GPU compute: selected experts execute after they are resident
```

The primary design choices are:

| Decision | Options | Consequence |
|---|---|---|
| Cold expert handling | Transfer weights to GPU; execute expert on CPU; lower-precision substitute; alter routing | Trades PCIe traffic, CPU compute, accuracy, and implementation complexity. |
| Cache contents | Static hot set; LRU; LFU; per-domain profile; learned/predicted set | Determines cache-miss rate. |
| Prefetch look-ahead | Previous token; next-layer gate; learned model; speculative draft; concurrent requests | Determines whether transfer is hidden before a miss. |
| Cache partition | Equal capacity per layer; static nonuniform allocation; online allocation | Expert demand and prediction quality differ by layer. |
| Transfer schedule | Synchronous; asynchronous stream; chunks/tiles; preemptible | Determines overlap and tail latency. |
| Weight representation | Uniform 4-bit; expert-wise mixed precision; compressed/repacked storage | Controls bytes moved and cache capacity. |
| Fidelity rule | Exact router versus resident-expert substitution | Exact designs preserve outputs; substitution designs may improve speed further but need quality evaluation. |

---

## 4. Core findings from recent work

### 4.1 Simple caching helps, but locality is model- and workload-dependent

**Mixtral-Offloading** was an early consumer-hardware demonstration. It observed short route repetitions, kept recently used experts in a GPU LRU cache, and used speculative loading. It explicitly notes that LRU ignores expert frequency, layer-specific cache needs, and sequential routing structure. [Fast Inference of MoE Language Models with Offloading, 2023](https://arxiv.org/abs/2312.17238)

**OLMoE** shows why this cannot be assumed from architecture alone. OLMoE reports high specialization, rare co-activation, and domain/vocabulary specialization. It is a useful transparent trace model, but its small 7B total size means it does not naturally create a severe offload problem on an 8 GB GPU when quantized. [OLMoE, 2024](https://arxiv.org/abs/2409.02060)

**Not All Models Suit Expert Offloading** systematically evaluated routing locality across 20 MoE models. It introduces Segment Routing Best Performance and Segment Cache Best Hit Rate, and finds that local routing consistency varies by architecture. Models using MoE every layer and no shared experts tend to be more cacheable; domain specialization contributes more than vocabulary specialization. This makes an offline locality study a necessary first phase for any new cache policy. [Paper, 2025](https://arxiv.org/abs/2505.16056)

### 4.2 Expert loading, rather than MoE arithmetic, is often the bottleneck

**MoE-Infinity** uses request-level expert traces to reveal selective activation, group activation, and skewed reuse, then uses those traces for expert caching and prefetching. It is a foundational direct predecessor for expert-cache work. [Paper, 2024](https://arxiv.org/abs/2401.14361)

**Fiddler** offers a different response to a cache miss: execute the cold expert on the CPU and move activations, rather than copying a large expert-weight matrix to the GPU. This can be superior when the expert is much larger than its activation. It is a crucial baseline for a device with modest PCIe bandwidth and a capable CPU, although its original implementation targets AVX-512-capable CPUs and uncompressed Mixtral. [ICLR 2025 paper](https://arxiv.org/abs/2402.07033)

**EdgeMoE** places non-expert weights in device memory and fetches expert weights only when active. It combines expert-wise bitwidth adaptation with preloading, showing that the number of transferred bytes is as important as cache-hit rate. [IEEE TMC, 2025](https://ieeexplore.ieee.org/document/10906629)

**HOBBIT** makes mixed precision dynamic: cache-miss experts may be loaded in a lower precision when their importance permits it. Its three levels are token-level dynamic loading, layer-level prefetching, and sequence-level multidimensional caching. It is implemented on llama.cpp and is highly relevant to edge inference, but it is not an exact-execution baseline because precision may change. [Paper, 2024](https://arxiv.org/abs/2411.01433)

### 4.3 Predictive prefetching is the dominant line of work

**SiDA-MoE** uses an offline-trained hash/predictor to predict activation and offload inactive experts; its design replaces the router function for its target setting, so quality/fidelity must be assessed carefully when comparing it with an exact router-preserving runtime. [MLSys 2024 paper](https://proceedings.mlsys.org/paper_files/paper/2024/file/698cfaf72a208aef2e78bcac55b74328-Paper-Conference.pdf)

**ProMoE** develops a learned predictor and a prefetcher coordinated through chunked prefetching, early preemption, and reordered inference. It proposes the GoodPred metric because raw prediction accuracy alone ignores predictor cost and the value of false positives. It integrates with both Transformers and llama.cpp. [Paper, 2024](https://arxiv.org/abs/2410.22134)

**AdapMoE** exploits the similarity of adjacent-layer activations to use later-layer gates for look-ahead. It also allocates nonuniform cache capacity across layers with a dynamic-programming formulation. Its contribution mixes exact prefetch/caching with adaptive gating that reduces the number of selected experts, so evaluate its components separately. [ICCAD 2024 paper](https://arxiv.org/abs/2408.10284)

**ExpertFlow** uses a lightweight routing-path predictor with real-time error correction and dynamic token scheduling. Its focus is a flexible scheduler rather than a fixed cache policy. [Paper, 2024](https://arxiv.org/abs/2410.17954)

**DAOP** performs per-sequence CPU/GPU allocation and selectively pre-calculates predicted experts on the CPU. It is a direct on-device baseline and is peer-reviewed at DATE 2025. [Paper](https://ieeexplore.ieee.org/document/10992741)

**fMoE / FineMoE** uses fine-grained expert patterns plus semantic hints in prompts to guide prefetch, cache, and offload decisions. Its reported setting is multi-GPU serving, so its results cannot be transferred directly to a batch-1 laptop result. [Paper, 2025](https://arxiv.org/abs/2502.05370)

**DuoServe-MoE** separates prefill and decode. It uses popularity, inter-layer affinity, and past activation paths in its predictor, then schedules prefill and decode differently. This split is important: a policy that helps decode should not be assumed to help prompt processing. [Paper, 2025](https://arxiv.org/abs/2509.07379)

**ST-MoE** reports cross-layer and consecutive-token correlations across application domains, then uses those signals to stage future experts. Its contribution includes a specialized reconfigurable hardware design; a laptop implementation should borrow the predictor idea without claiming its hardware contribution. [Paper, 2026](https://arxiv.org/abs/2606.15453)

**DoMoE** is a peer-reviewed 2026 domain-aware predictor. It directly frames the key tension: wrong predictions add redundant transfer, while a costly predictor can erase the latency benefit. This is a close conceptual baseline for workload-specialized cache initialization. [IJCAI 2026 paper](https://ijcai.org/proceedings/2026/657)

### 4.4 Recent work exposes the limits of prefetch-only designs

**Speculating Experts Accelerates Inference** predicts future experts from internal representations and can execute predicted experts. It reports up to a 14% reduction in time per output token. Its speculative execution can change which expert output is used, so it belongs in an approximate-inference comparison. [Paper, 2026](https://arxiv.org/abs/2603.19289)

**ADEPT** uses two stages: domain-aware preload during prefill and locality-aware prediction during decoding. It is peer-reviewed in IEEE Access and directly focuses on memory-constrained GPUs. [Paper, 2026](https://ieeexplore.ieee.org/document/11397596)

**STEP** is an ISCA 2026 system that combines spatio-temporal prediction with adaptive layer-wise expert allocation. It confirms that cache allocation must be treated as a system decision rather than a uniform per-layer constant. [Paper](https://ieeexplore.ieee.org/document/11617726)

**SMoE** is also ISCA 2026 and changes the usual exactness rule: it substitutes low-importance active experts with functionally similar resident experts. This sharply reduces transfer cost but requires task-quality measurements rather than output-token equality. [Paper](https://ieeexplore.ieee.org/document/11617966)

**Bevy** presents a critical negative finding: once a GPU cache contains many required experts, a predictor's precision can fall, and speculative prefetching can waste scarce bandwidth and cache space. Instead, it interleaves concurrent requests so a ready request runs ahead, exposes its actual future route, and creates useful transfer overlap without prediction. It is highly relevant to multi-request local applications, but does not replace a batch-1 policy. [Paper, November 2026 preprint](https://arxiv.org/abs/2611.04794)

### 4.5 Multi-tier memory and consumer hardware

**SSD-LLaMA** extends the hierarchy to SSD → RAM → VRAM and executes every selected expert without pruning or substitution. It shows that three-tier expert delivery can run models beyond RAM capacity, but its reported hardware includes an RTX 5090 and up to 32 GB RAM, far beyond the target laptop. [Paper, 2026](https://arxiv.org/abs/2609.18110)

**Does MoE Help Inference on Consumer and Edge Hardware?** benchmarks OLMoE against dense models on Apple M2 Pro and Jetson Orin Nano 8 GB. It is directly relevant evidence that sparse active parameters do not automatically translate into better local inference; dispatch and offload overhead can dominate. It does not test an RTX 5060 laptop. [Paper, 2026](https://arxiv.org/abs/2606.21428)

---

## 5. Research taxonomy

| Family | Representative work | Core idea | Exact original routing? | Main limitation for this project |
|---|---|---|---|---|
| Reactive cache | Mixtral-Offloading | LRU cache plus speculative loading | Yes | Does not prioritize cache value beyond recency. |
| Trace-informed cache | MoE-Infinity | Request traces guide cache/prefetch | Yes | Earlier generation of models and server-oriented evaluation. |
| CPU execution on miss | Fiddler | Move activations, compute cold experts on CPU | Yes | CPU capability strongly affects outcome. |
| Learned prefetch | ProMoE, ExpertFlow, DoMoE | Predict next expert sets | Usually yes | False positives consume PCIe and VRAM. |
| Cross-layer look-ahead | AdapMoE, ST-MoE | Use adjacent-layer similarity/affinity | Prefetch part: yes | May add gating/routing modifications in the full method. |
| Phase-aware scheduling | DuoServe-MoE | Different prefill and decode policies | Yes | More complex; results may depend on batch/service settings. |
| Mixed precision | EdgeMoE, HOBBIT | Reduce expert bytes or precision on misses | Not bit-exact | Requires quality validation. |
| Expert substitution | SMoE | Use similar resident expert instead of a miss | No | Quality changes are central, not incidental. |
| Concurrent-request runahead | Bevy | Reveal true future routes by interleaving requests | Yes | Needs concurrent requests; not a pure single-stream solution. |
| SSD tier | SSD-LLaMA | Manage SSD, RAM, VRAM together | Yes | Needs much larger storage/RAM setup than this laptop. |

---

## 6. What is already known, and what cannot be claimed

Do **not** claim:

- the first study of expert caching or prefetching;
- the first use of routing patterns to predict experts;
- the first consumer/edge MoE offloading system;
- that a high cache hit rate alone proves speedup;
- that any prefetch policy improves prefill and decode equally.

The literature already establishes all of those broad ideas.

Also do not confuse routing entropy with memory pressure. With a fixed top-k router and equal-size experts, entropy does not directly change the number of expert weights required for a token. It may predict uncertainty and therefore the risk of an incorrect prefetch, but it is not itself a VRAM measurement.

---

## 7. A viable paper position for the RTX 5060 laptop

The defensible contribution is a **measured, exact-routing, batch-1 study of cache decisions under an explicit 8 GB VRAM and 16 GB RAM envelope**, rather than a generic new prefetch proposal.

### Proposed question

> Under an 8 GB laptop-GPU budget, when does an expert-cache prediction have enough expected benefit to justify its transfer and eviction cost during single-request MoE decoding?

### Distinctive angle

Most reported systems use servers with 24 GB or more VRAM, very large host memory, multi-GPU serving, specialized accelerators, or hardware simulation. A laptop experiment should focus on:

1. **strict byte budgets:** every policy gets the same GPU expert-cache bytes;
2. **real transfer timings:** pageable RAM, pinned RAM where possible, and PCIe copy times;
3. **prediction harm:** measure wasted-prefetch bytes, evictions caused by false positives, and p95 token latency;
4. **single-request decode:** report separately from prefill and multi-request serving;
5. **exactness:** all requested experts are eventually executed, with output-token equality against a fully resident reference whenever feasible;
6. **thermal/power behavior:** laptop GPU clocks, power, and temperature can change the apparent benefit of overlap.

### Model strategy

- Use **OLMoE-1B-7B** to collect router traces and validate an exact cache simulator. Its openness makes it ideal for instrumentation.
- Use **Qwen1.5-MoE-A2.7B** as a practical GPU/RAM stress model. It has 14.3B total and 2.7B active parameters, making full 4-bit residency tight once runtime buffers are included. [Official page](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B)
- Do not begin with a 16B or larger MoE whose host footprint risks exhausting the laptop's 16 GB RAM. Host swapping would turn the experiment into an uncontrolled SSD benchmark.

---

## 8. A concrete, exact-routing policy worth evaluating

The policy should not simply predict the most likely experts. It should predict **expected useful value per byte**.

For candidate layer-expert `e`, estimate:

`benefit(e) = P(e is used within horizon h) × expected_miss_stall(e)`

`cost(e) = transfer_time(e) + eviction_regret(e) + wasted_cache_time(e)`

Prefetch or retain `e` only when:

`benefit(e) > cost(e)`

Signals for `P(use)`:

- same-layer route reuse from previous decoded tokens;
- cross-layer conditional route affinity;
- per-request prefill trace;
- workload-domain profile;
- expert popularity adjusted by current request history.

The eviction victim should be the resident layer-expert with the lowest expected value, not automatically the least recently used one.

This is a useful research framing because it tests the missing practical question: *when should a prediction be ignored because a wrong prefetch is more expensive than a cache miss?* The design remains exact-routing and does not depend on retraining or changing top-k selection.

---

## 9. Experimental requirements

### Required baselines

1. On-demand, no retained expert cache.
2. Static frequency-based cache.
3. LRU.
4. LFU.
5. Previous-token temporal reuse.
6. Cross-layer look-ahead.
7. Oracle future-routing cache: offline upper bound, not deployable.
8. Proposed benefit-cost policy.
9. CPU execution on cold misses, if the CPU kernel/runtime makes this practical; this captures the Fiddler alternative.

### Required metrics

- expert-cache hit rate;
- per-layer hit rate;
- CPU→GPU transferred bytes;
- useful versus wasted prefetched bytes;
- prefetch precision and recall;
- number and reason for each eviction;
- average, p50, p95, and p99 decode-token latency;
- tokens per second;
- expert-load time on the critical path;
- predictor runtime and CPU/GPU overhead;
- GPU expert-cache bytes, total VRAM, CPU RAM, GPU clocks/power/temperature;
- exact output-token agreement with the full-resident model where possible.

### Workloads

Use a fixed, disclosed set of code, mathematical reasoning, prose, and mixed conversational prompts. Do not train and evaluate a domain-profiled cache on the same prompts. Split traces by request, not by token, to avoid leaking a conversation's routing path into evaluation.

### Key plots

1. Cache budget versus hit rate, per policy.
2. Cache budget versus p95 decode latency, per policy.
3. Prefetch precision versus wasted bytes.
4. Transfer overlap percentage versus token latency.
5. Oracle-gap chart: proposed policy performance divided by oracle cache performance.
6. Per-domain differences in cacheability.

---

## 10. Practical conclusion

The field has moved beyond the question “can we cache MoE experts?” The current question is:

> Given a small, competing VRAM budget, can the runtime decide when a predicted expert is valuable enough to retain or prefetch, without making false positives worse than misses?

That is the correct basis for a paper on MoE decoding memory management for the target device.
