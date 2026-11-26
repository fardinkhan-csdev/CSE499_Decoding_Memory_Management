import json
import time
from pathlib import Path
import torch

def benchmark_h2d(size_mb: float, pinned: bool, iters: int = 30, warmup: int = 5):
    num_elements = int((size_mb * 1024 * 1024) / 2)  # float16 / bfloat16 = 2 bytes
    cpu_tensor = torch.empty(num_elements, dtype=torch.float16, pin_memory=pinned)
    gpu_tensor = torch.empty(num_elements, dtype=torch.float16, device="cuda")

    for _ in range(warmup):
        gpu_tensor.copy_(cpu_tensor, non_blocking=pinned)
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        gpu_tensor.copy_(cpu_tensor, non_blocking=pinned)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    times_ms.sort()
    avg_ms = sum(times_ms) / len(times_ms)
    p50_ms = times_ms[len(times_ms) // 2]
    p95_ms = times_ms[int(len(times_ms) * 0.95)]
    bw_gbps = (size_mb / 1024.0) / (avg_ms / 1000.0)
    return {
        "size_mb": size_mb,
        "pinned": pinned,
        "avg_ms": round(avg_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "bandwidth_gb_s": round(bw_gbps, 2),
    }

def main():
    assert torch.cuda.is_available(), "CUDA is not available!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"GPU: {gpu_name} ({vram_gb} GB VRAM)")

    # Typical quantized/FP16 expert sizes (e.g., 4MB to 64MB)
    sizes_mb = [1, 2, 4, 8, 16, 32, 64]
    results = []

    print("\n--- Benchmarking CPU -> GPU (PCIe) Transfer Latency ---")
    print(f"{'Size(MB)':>8} | {'Pinned':>6} | {'Avg(ms)':>8} | {'P50(ms)':>8} | {'P95(ms)':>8} | {'BW(GB/s)':>8}")
    print("-" * 62)

    for s in sizes_mb:
        for pinned in [False, True]:
            res = benchmark_h2d(s, pinned=pinned)
            results.append(res)
            print(f"{res['size_mb']:>8} | {str(res['pinned']):>6} | {res['avg_ms']:>8.3f} | {res['p50_ms']:>8.3f} | {res['p95_ms']:>8.3f} | {res['bandwidth_gb_s']:>8.2f}")

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "pcie_benchmark.json"
    with open(out_file, "w") as f:
        json.dump({"gpu": gpu_name, "vram_gb": vram_gb, "benchmarks": results}, f, indent=2)
    print(f"\nSaved results to {out_file}")

if __name__ == "__main__":
    main()
