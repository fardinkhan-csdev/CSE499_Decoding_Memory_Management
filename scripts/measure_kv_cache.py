import json
from pathlib import Path
import torch

def main():
    assert torch.cuda.is_available(), "CUDA not available"

    # Read OLMoE-1B-7B config from D:\hf_cache if present
    num_layers = 16
    num_kv_heads = 16
    head_dim = 128
    hidden_size = 2048

    cfg_candidates = list(Path(r"D:\hf_cache\hub\models--allenai--OLMoE-1B-7B-0924\snapshots").glob("*/config.json"))
    if cfg_candidates:
        with open(cfg_candidates[0]) as f:
            cfg = json.load(f)
        num_layers = cfg.get("num_hidden_layers", 16)
        num_kv_heads = cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 16))
        hidden_size = cfg.get("hidden_size", 2048)
        head_dim = hidden_size // cfg.get("num_attention_heads", 16)

    print(f"OLMoE-1B-7B KV Config: {num_layers} layers | {num_kv_heads} KV heads | head_dim={head_dim} | fp16")
    print(f"{'SeqLen':>8} | {'Allocated(MB)':>14} | {'KB/token':>10} | {'Remaining 8GB(MB)':>18}")
    print("-" * 58)

    seq_lens = [64, 128, 256, 512, 1024, 2048, 4096]
    results = []
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)

    for seq_len in seq_lens:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()

        # Allocate K and V tensors for all layers: (batch=1, num_kv_heads, seq_len, head_dim)
        kv_tensors = []
        for _ in range(num_layers):
            k = torch.empty((1, num_kv_heads, seq_len, head_dim), dtype=torch.float16, device="cuda")
            v = torch.empty((1, num_kv_heads, seq_len, head_dim), dtype=torch.float16, device="cuda")
            kv_tensors.append((k, v))

        kv_bytes = torch.cuda.memory_allocated() - base_mem
        kv_mb = kv_bytes / (1024**2)
        kb_per_tok = (kv_bytes / 1024.0) / seq_len
        remaining_mb = total_vram_mb - kv_mb

        results.append({
            "seq_len": seq_len,
            "kv_cache_mb": round(kv_mb, 2),
            "kb_per_token": round(kb_per_tok, 2),
            "remaining_vram_mb": round(remaining_mb, 2),
        })
        print(f"{seq_len:>8} | {kv_mb:>14.2f} | {kb_per_tok:>10.2f} | {remaining_mb:>18.2f}")
        del kv_tensors

    out_file = Path(r"D:\Decoding Memory Management\results\kv_cache_growth.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump({
            "model": "allenai/OLMoE-1B-7B-0924",
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "dtype": "float16",
            "measurements": results,
        }, f, indent=2)
    print(f"\nSaved to {out_file}")

if __name__ == "__main__":
    main()
