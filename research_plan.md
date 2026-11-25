# Decoding Memory Management in MoE Models
> **Research Topic:** Memory Management During Mixture-of-Experts Inference on Consumer Hardware  
> **Hardware:** RTX 5060 Laptop — 8GB VRAM, 16GB RAM  
> **Target Model:** OLMoE-1B-7B (7B total params, 1B active, ~3.5GB at 4-bit)  
> **Note:** Chinchilla scaling laws are irrelevant here — this is an inference systems problem, not a training optimization problem.

---

## 1. The Core Problem

When an MoE model generates tokens, three primary components compete over the same VRAM pool simultaneously:

```
VRAM (8GB)
├── Model weights       → fixed, loaded once (~3.5GB for OLMoE at 4-bit)
├── KV Cache            → grows every token, never shrinks mid-generation
└── Activation buffers  → spikes unpredictably during long context forward passes
```

**The tension:** As generation continues, the KV cache expands token by token. Eventually, it begins encroaching on the headroom needed for dynamic activation buffers and intermediate routing states. While data-center clusters hide this via multi-GPU expert parallelism, consumer hardware experiences sudden OOMs or severe memory throttling. Characterizing *when* this occurs, *how fast* it happens, and *whether expert routing patterns correlate with memory pressure* is an open systems question.

---

## 2. Research Question

> *How does KV cache growth interact with expert activation memory during autoregressive decoding in an MoE model, and can routing patterns predict memory pressure spikes before they occur?*

### Sub-questions
1. What is the per-step VRAM breakdown (weights / KV cache / activations) across a full generation run on constrained hardware?
2. Do certain experts consistently co-activate together across layers during inference (spatial and temporal co-activation patterns)?
3. Does the input domain (code vs. math vs. natural language) produce measurably different memory footprint curves?
4. At what context/generation length does memory contention become critical on an 8GB VRAM envelope?
5. Can the router's gating logits serve as an early warning indicator for upcoming memory pressure?

---

## 3. Why This Is Novel

| Existing Work | The Gap |
|---|---|
| **Spatio-Temporal Expert Prefetching (arXiv:2606.15453)**: Studies routing locality on large multi-node clusters. | Has not been analyzed on a **single consumer GPU** where the KV cache, active experts, and activation buffers share a tight 8GB pool. |
| **Offloading Engines (vLLM / llama.cpp)**: Engineering solutions tuned for heavy CPU-RAM/host configurations. | Lacks a systematic **empirical measurement study** of memory competition and fragmentation during steady-state decoding at consumer scale. |
| **MoE Routing Collapse Literature**: Centers on pre-training and alignment dynamics. | Little to no exploration of how **inference-time memory pressure** feeds back into or correlates with dynamic routing behavior. |

**Your core contribution:** The first rigorous measurement study evaluating VRAM competition between KV cache growth and expert activations during MoE decoding on consumer-tier hardware, coupled with a routing-pattern-based memory pressure analysis.

---

## 4. Experimental Setup

### Hardware Profile
| Component | Spec |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop (8GB VRAM) |
| RAM | 16GB System Memory |
| OS | Windows |

### Target Model: OLMoE-1B-7B
- **Parameters:** 7B total, **1B active per token**
- **Architecture:** 64 fine-grained experts per layer, top-8 routing
- **Footprint:** ~3.5GB under 4-bit quantization (bitsandbytes / GGUF) — fits cleanly inside 8GB VRAM while leaving ~4.5GB buffer for context and activations.
- **Openness:** Fully open weights and instrumentable PyTorch layers.

### Software Stack
- `torch` + `transformers`: Base runtime and inference harness.
- `torch.cuda.memory_stats()` / `torch.cuda.memory_allocated()`: Granular step-level VRAM accounting.
- PyTorch forward hooks: Non-invasive interception of router logits and expert selection tensors.
- `bitsandbytes`: 4-bit weight quantization.
- `matplotlib` / `seaborn`: Visualization of co-activation heatmaps and memory trajectories.

---

## 5. Methodology & Execution Phases

### Phase 1: Baseline Profiling & VRAM Breakdown
Instrument a step-by-step profiling loop over standardized generation benchmarks across lengths $T \in \{64, 128, 256, 512, 1024\}$ tokens:
- Measure `torch.cuda.memory_allocated()` vs. `torch.cuda.memory_reserved()`.
- Isolate the static model footprint from dynamic components (KV cache allocation vs. temporary forward activation overhead).
- Track tokens-per-second degradation as context lengthens.

### Phase 2: Routing Trace Collection
Attach a PyTorch `register_forward_hook` directly to the MoE gating layers:
```python
def router_hook(module, input, output):
    # output contains routing logits / top-k selection indices
    log_expert_selection(output)

model.layers[i].mlp.gate.register_forward_hook(router_hook)
```
Capture and record:
- The exact expert indices activated per layer per decode step.
- Gating entropy: $H(G) = -\sum p_i \log p_i$ (measuring routing dispersion vs. concentration).
- Position in sequence.

### Phase 3: Pattern & Contention Analysis
Process the collected execution traces:
- **Co-activation Matrices:** Calculate mutual activation probabilities $P(E_i \cap E_j)$ across layers.
- **Domain Differences:** Compare routing dispersion and memory usage across code (e.g., HumanEval), math (e.g., GSM8k), and conversational prose.
- **Temporal Locality:** Measure the probability that an expert called at step $t$ is reused within window $t+k$.
- **Entropy vs. Memory Correlation:** Assess whether routing entropy changes or collapses as the KV cache consumes the remaining headroom.

### Phase 4: Routing-Aware Pressure Prediction
Evaluate whether router signals (entropy shifts, sudden bursts in rare expert activations) can predict upcoming VRAM spikes prior to kernel allocation, establishing a proactive warning mechanism for consumer runtimes.

---

## 6. Key Evaluation Metrics

| Metric | Purpose |
|---|---|
| **VRAM Consumption Curve (MB/token)** | Quantifies memory competition rate during decoding. |
| **Expert Co-activation Frequency** | Identifies structural clusters and spatial locality. |
| **Temporal Reuse Probability ($k$-step)** | Validates cache retention and eviction viability. |
| **Routing Entropy ($H$)** | Tracks router confidence and dispersion across sequence steps. |
| **Throughput (tokens/sec)** | Tracks hardware performance degradation under memory pressure. |

---

## 7. Deliverables

1. **Empirical Measurement Dataset:** Trace profiles of KV cache growth vs. expert activation footprints on consumer hardware.
2. **MoE Routing Trace Suite:** Open-source dataset capturing OLMoE expert activations across code, math, and prose.
3. **Analytical Paper / Report:** Documenting consumer-tier MoE memory bottlenecks, temporal/spatial locality insights, and a lightweight memory pressure heuristic.

---

## 8. Relevant Literature to Cite

1. **OLMoE Technical Report** (Muennighoff et al., 2024): Base architecture reference.
2. **Spatio-Temporal Expert Prefetching Framework** (arXiv:2606.15453, 2026): Theoretical foundation for routing locality.
3. **FluxMoE: Paged Virtual Memory for LLM Serving** (2025/2026): Dynamic allocation strategies.
4. **PiKV: Decoupled KV Storage for Sparse Architectures** (2025/2026): KV cache behaviors in MoEs.
5. **vLLM / llama.cpp Memory Management Technical Docs**: Baseline engineering practices.

---

## 9. Target Publication / Presentation Venues

- **Systems & ML Conferences:** MLSys, ASPLOS, OSDI (Systems track).
- **Workshops:** NeurIPS / ICML Workshop on Resource-Constrained Learning and Efficient Inference.
- **Academic Milestones:** Undergraduate / Master's thesis, faculty research technical report, or arXiv preprint.
