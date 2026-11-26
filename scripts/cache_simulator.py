import json
from collections import OrderedDict, Counter
from pathlib import Path

def load_pcie_latency_ms(expert_size_mb: float = 4.0, pinned: bool = True) -> float:
    bench_file = Path(r"D:\Decoding Memory Management\results\pcie_benchmark.json")
    if bench_file.exists():
        with open(bench_file) as f:
            data = json.load(f)
        for row in data["benchmarks"]:
            if row["size_mb"] == expert_size_mb and row["pinned"] == pinned:
                return row["avg_ms"]
    return 0.610  # fallback from RTX 5060 benchmark

class ExpertCacheSimulator:
    def __init__(self, capacity: int, transfer_ms: float):
        self.capacity = capacity
        self.transfer_ms = transfer_ms
        self.cache = OrderedDict()  # (layer, expert) -> last_used_step
        self.freq = Counter()
        self.hits = 0
        self.misses = 0
        self.prefetches = 0
        self.false_prefetches = 0
        self.total_stall_ms = 0.0
        self.step_stalls = []
        self.prefetched_unused = set()

    def access(self, key, step: int):
        self.freq[key] += 1
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            self.cache[key] = step
            self.prefetched_unused.discard(key)
            return 0.0
        else:
            self.misses += 1
            self._insert(key, step, policy="lru")
            self.total_stall_ms += self.transfer_ms
            return self.transfer_ms

    def _insert(self, key, step: int, policy: str):
        if len(self.cache) >= self.capacity:
            if policy == "lfu":
                victim = min(self.cache.keys(), key=lambda k: (self.freq[k], self.cache[k]))
                del self.cache[victim]
            else:
                victim, _ = self.cache.popitem(last=False)
            if victim in self.prefetched_unused:
                self.false_prefetches += 1
                self.prefetched_unused.discard(victim)
        self.cache[key] = step

    def prefetch(self, key, step: int, policy: str = "lru"):
        if key not in self.cache:
            self.prefetches += 1
            self._insert(key, step, policy=policy)
            self.prefetched_unused.add(key)

def run_policy(trace_steps, capacity: int, transfer_ms: float, policy: str, shrink_per_step: float = 0.0):
    sim = ExpertCacheSimulator(capacity, transfer_ms)
    recent_history = Counter()
    expert_size_bytes = 4.0 * 1024 * 1024  # 4 MB per expert
    lambda_w = transfer_ms / expert_size_bytes  # time-equivalent penalty per wasted byte

    for step_idx, step_data in enumerate(trace_steps):
        step = step_data["step"]
        # Dynamically shrinking B_expert(t) as KV cache grows
        sim.capacity = max(16, int(capacity - step_idx * shrink_per_step))
        while len(sim.cache) > sim.capacity:
            sim.cache.popitem(last=False)

        step_stall = 0.0
        for layer_data in step_data["layers"]:
            l = layer_data["layer"]
            experts = layer_data["experts"]
            for e in experts:
                key = (l, e)
                if policy == "lfu":
                    sim.freq[key] += 1
                    if key in sim.cache:
                        sim.hits += 1
                        sim.cache[key] = step
                    else:
                        sim.misses += 1
                        sim._insert(key, step, policy="lfu")
                        sim.total_stall_ms += transfer_ms
                        step_stall += transfer_ms
                else:
                    step_stall += sim.access(key, step)
                recent_history[key] += 1

            # Prefetching logic for next step
            if policy == "naive_prefetch":
                for e in experts[:2]:
                    sim.prefetch((l, e), step)
            elif policy == "cost_aware":
                # V(e,v) = P_e * T_stall_saved - T_unhidden - lambda_w*(1-P_e)*B_e - T_eviction_regret(v)
                total_obs = max(sum(recent_history.values()), 1)
                for e in experts[:2]:
                    key = (l, e)
                    if key in sim.cache:
                        continue
                    p_e = min(1.0, (recent_history[key] / total_obs) * 16.0)
                    t_stall_saved = transfer_ms
                    t_unhidden = 0.2 * transfer_ms  # partial PCIe overlap
                    wasted_cost = lambda_w * (1.0 - p_e) * expert_size_bytes
                    # Eviction regret based on LRU victim's historical frequency
                    t_regret = 0.0
                    if len(sim.cache) >= sim.capacity:
                        victim = next(iter(sim.cache))
                        p_victim = min(1.0, (recent_history[victim] / total_obs) * 16.0)
                        t_regret = p_victim * transfer_ms
                    v_score = p_e * t_stall_saved - t_unhidden - wasted_cost - t_regret
                    if v_score > 0:
                        sim.prefetch(key, step)

        sim.step_stalls.append(step_stall)

    total_accesses = sim.hits + sim.misses
    hit_rate = (sim.hits / total_accesses * 100.0) if total_accesses else 0.0
    sorted_stalls = sorted(sim.step_stalls)
    p95_stall = sorted_stalls[int(len(sorted_stalls) * 0.95)] if sorted_stalls else 0.0
    pcie_mb = (sim.misses + sim.prefetches) * 4.0

    return {
        "policy": policy,
        "hit_rate_pct": round(hit_rate, 2),
        "total_stall_ms": round(sim.total_stall_ms, 2),
        "p95_step_stall_ms": round(p95_stall, 2),
        "pcie_traffic_mb": round(pcie_mb, 1),
        "false_prefetches": sim.false_prefetches,
    }

def main():
    trace_file = Path(r"D:\Decoding Memory Management\traces\olmoe_traces.json")
    if not trace_file.exists():
        print(f"Trace file not found at {trace_file}.")
        print("Run `python scripts/log_router_traces.py` first to collect real OLMoE traces.")
        return

    with open(trace_file) as f:
        data = json.load(f)

    transfer_ms = load_pcie_latency_ms(expert_size_mb=4.0, pinned=True)
    num_layers = data["num_layers"]
    num_experts = data["num_experts"]
    total_experts = num_layers * num_experts
    capacity = int(total_experts * 0.50)  # 50% cache budget

    print(f"Loaded traces: {num_layers} layers x {num_experts} experts = {total_experts} total")
    print(f"Cache capacity (50%): {capacity} experts | Transfer latency: {transfer_ms} ms/expert\n")

    all_results = {}
    for domain, steps in data["traces"].items():
        print(f"=== Domain: {domain} ===")
        print(f"{'Policy':<16} | {'Hit%':>6} | {'TotalStall(ms)':>14} | {'P95Stall(ms)':>12} | {'PCIe(MB)':>9} | {'FalsePref':>9}")
        print("-" * 78)
        domain_res = []
        for pol in ["lru", "lfu", "naive_prefetch", "cost_aware"]:
            res = run_policy(steps, capacity, transfer_ms, pol)
            domain_res.append(res)
            print(f"{res['policy']:<16} | {res['hit_rate_pct']:>5.1f}% | {res['total_stall_ms']:>14.1f} | {res['p95_step_stall_ms']:>12.1f} | {res['pcie_traffic_mb']:>9.1f} | {res['false_prefetches']:>9}")
        all_results[domain] = domain_res
        print()

    out_file = Path(r"D:\Decoding Memory Management\results\sim_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved simulation results to {out_file}")

if __name__ == "__main__":
    main()
