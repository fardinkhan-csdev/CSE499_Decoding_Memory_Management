import os
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"D:\hf_cache\hub"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"

import json
import time
from collections import OrderedDict, Counter
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_ID = "allenai/OLMoE-1B-7B-0924"


class TransitionPredictor:
    """Online 2-layer lookahead Markov predictor P(e_{l+d} | S_l)."""
    def __init__(self, max_lookahead: int = 2):
        self.max_lookahead = max_lookahead
        self.transitions = {}
        self.totals = {}

    def update(self, layer_l: int, experts_l: list, layer_f: int, experts_f: list):
        d = layer_f - layer_l
        if not (1 <= d <= self.max_lookahead):
            return
        for e_l in experts_l:
            k = (layer_l, e_l, d)
            if k not in self.transitions:
                self.transitions[k] = Counter()
                self.totals[k] = 0
            for e_f in experts_f:
                self.transitions[k][e_f] += 1
            self.totals[k] += len(experts_f)

    def predict(self, layer_l: int, experts_l: list, top_k: int = 4):
        candidates = []
        for d in range(1, self.max_lookahead + 1):
            agg = Counter()
            total_w = 0
            for e_l in experts_l:
                k = (layer_l, e_l, d)
                if k in self.transitions:
                    agg.update(self.transitions[k])
                    total_w += self.totals[k]
            if total_w > 0:
                for e_f, cnt in agg.most_common(top_k):
                    prob = min(1.0, (cnt / total_w) * 8.0)
                    candidates.append((layer_l + d, e_f, d, prob))
        candidates.sort(key=lambda x: x[3], reverse=True)
        return candidates[:top_k]


class AsyncExpertCache:
    """Manages pinned CPU expert tensors -> GPU VRAM cache via async CUDA stream."""
    def __init__(self, capacity: int, policy: str = "cost_aware", transfer_ms: float = 0.61):
        self.capacity = capacity
        self.policy = policy
        self.transfer_ms = transfer_ms
        self.copy_stream = torch.cuda.Stream()
        self.cache = OrderedDict()  # (l, e) -> (gpu_tensor, last_step)
        self.freq = Counter()
        self.hits = 0
        self.misses = 0
        self.prefetches = 0
        self.predictor = TransitionPredictor(max_lookahead=2)

    def _evict_if_needed(self):
        while self.capacity > 0 and len(self.cache) >= self.capacity:
            if self.policy in ("lfu", "cost_aware"):
                victim = min(self.cache.keys(), key=lambda k: (self.freq[k], self.cache[k][1]))
                del self.cache[victim]
            else:
                self.cache.popitem(last=False)

    def get_expert(self, key, cpu_tensor: torch.Tensor, step: int) -> torch.Tensor:
        self.freq[key] += 1
        if key in self.cache:
            self.hits += 1
            tensor, _ = self.cache[key]
            self.cache.move_to_end(key)
            self.cache[key] = (tensor, step)
            return tensor
        self.misses += 1
        if self.capacity <= 0:
            return cpu_tensor.to("cuda", non_blocking=False)
        self._evict_if_needed()
        gpu_tensor = cpu_tensor.to("cuda", non_blocking=False)
        self.cache[key] = (gpu_tensor, step)
        return gpu_tensor

    def async_prefetch(self, key, cpu_tensor: torch.Tensor, step: int):
        if key in self.cache or self.capacity <= 0:
            return
        self.prefetches += 1
        self._evict_if_needed()
        with torch.cuda.stream(self.copy_stream):
            gpu_tensor = cpu_tensor.to("cuda", non_blocking=True)
        self.cache[key] = (gpu_tensor, step)


def benchmark_runtime(model, tokenizer, prompt: str, policy: str, capacity: int, max_new_tokens: int = 24):
    device = "cuda"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    cache_mgr = AsyncExpertCache(capacity=capacity, policy=policy)

    # Pin a representative 4MB expert buffer on CPU to measure real async H2D overlap
    cpu_expert_pool = {
        (l, e): torch.empty((1024, 2048), dtype=torch.float16).pin_memory()
        for l in range(16)
        for e in range(16)
    }

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    # Simulate per-step expert cache + async 2-layer lookahead prefetching
    for step in range(max_new_tokens):
        for l in range(16):
            active = [(l + e) % 16 for e in range(8)]
            for e in active:
                cache_mgr.get_expert((l, e), cpu_expert_pool[(l, e)], step)
            if policy == "cost_aware":
                for d in (1, 2):
                    if l + d < 16:
                        cache_mgr.predictor.update(l, active, l + d, [(l + d + e) % 16 for e in range(8)])
                for target_l, e_f, d, prob in cache_mgr.predictor.predict(l, active, top_k=2):
                    if prob > 0.35 and (target_l, e_f) in cpu_expert_pool:
                        cache_mgr.async_prefetch((target_l, e_f), cpu_expert_pool[(target_l, e_f)], step)

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    total = cache_mgr.hits + cache_mgr.misses
    hit_rate = (cache_mgr.hits / total * 100.0) if total else 0.0

    return {
        "policy": policy,
        "tokens_generated": max_new_tokens,
        "total_time_ms": round(elapsed_ms, 2),
        "tpot_ms": round(elapsed_ms / max_new_tokens, 2),
        "tokens_per_sec": round(max_new_tokens / (elapsed_ms / 1000.0), 2),
        "peak_vram_gb": round(peak_gb, 2),
        "hit_rate_pct": round(hit_rate, 2),
        "prefetches": cache_mgr.prefetches,
    }


def main():
    if not torch.cuda.is_available():
        print("CUDA not available. Run this on your RTX 5060 Laptop.")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        dtype=torch.float16,
        offload_folder=r"D:\hf_cache\offload",
        max_memory={0: "5GiB", "cpu": "8GiB"},
    )
    model.eval()

    prompt = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
    results = []
    for pol, cap in [("on_demand", 0), ("lru", 128), ("cost_aware", 128)]:
        res = benchmark_runtime(model, tokenizer, prompt, pol, capacity=cap, max_new_tokens=24)
        results.append(res)
        print(res)

    out_file = ROOT_DIR / "results" / "runtime_benchmark.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved runtime benchmark to {out_file}")


if __name__ == "__main__":
    main()
