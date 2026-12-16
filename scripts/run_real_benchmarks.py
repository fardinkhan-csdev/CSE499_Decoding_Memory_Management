import os
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"D:\hf_cache\hub"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"

import json
import math
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from scripts.cache_simulator import load_pcie_latency_ms, run_policy

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_ID = "allenai/OLMoE-1B-7B-0924"


def collect_traces_and_ppl(model, tokenizer, texts, max_steps=64, compute_ppl=False):
    step_records = []
    current_step_layers = []
    hooks = []

    def make_hook(layer_idx: int):
        def hook_fn(module, inputs, output):
            logits = output[0] if isinstance(output, tuple) else output
            last_logits = logits.detach().float()
            if last_logits.dim() == 3:
                last_logits = last_logits[:, -1, :]
            elif last_logits.dim() == 2:
                last_logits = last_logits[-1:, :]
            topk = torch.topk(last_logits, k=8, dim=-1).indices[0].tolist()
            current_step_layers.append({"layer": layer_idx, "experts": topk})
        return hook_fn

    for idx, layer in enumerate(model.model.layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            hooks.append(layer.mlp.gate.register_forward_hook(make_hook(idx)))

    nlls = []
    for text in texts:
        if not text.strip():
            continue
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to("cuda:0")
        if compute_ppl and enc.input_ids.shape[1] > 1:
            with torch.no_grad():
                out = model(**enc, labels=enc.input_ids)
                nlls.append(out.loss.item())

        # Autoregressive decode trace collection
        input_ids = enc.input_ids[:, : min(32, enc.input_ids.shape[1])]
        past_key_values = None
        for _ in range(max_steps // len(texts)):
            current_step_layers = []
            with torch.no_grad():
                out = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True)
            past_key_values = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            input_ids = next_tok
            step_records.append({"step": len(step_records), "layers": list(current_step_layers)})

    for h in hooks:
        h.remove()

    ppl = round(math.exp(sum(nlls) / len(nlls)), 2) if nlls else None
    return step_records, ppl


def main():
    print("Loading WikiText-2 and GSM8K from HuggingFace...")
    wikitext = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_texts = [t for t in wikitext["text"] if len(t.strip()) > 100][:4]

    gsm8k = load_dataset("openai/gsm8k", "main", split="test")
    gsm_texts = [q for q in gsm8k["question"][:4]]

    humaneval = load_dataset("openai/openai_humaneval", split="test")
    code_texts = [p for p in humaneval["prompt"][:4]]

    print(f"Loading {MODEL_ID} (4-bit on RTX 5060)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="cuda:0")
    model.eval()

    wt_traces, wt_ppl = collect_traces_and_ppl(model, tokenizer, wt_texts, max_steps=64, compute_ppl=True)
    gsm_traces, _ = collect_traces_and_ppl(model, tokenizer, gsm_texts, max_steps=64, compute_ppl=False)
    code_traces, _ = collect_traces_and_ppl(model, tokenizer, code_texts, max_steps=64, compute_ppl=False)

    transfer_ms = load_pcie_latency_ms(4.0, True)
    total_experts = 16 * 64
    configs = [
        ("25pct_fixed", 0.25, 0.0),
        ("50pct_fixed", 0.50, 0.0),
        ("75pct_fixed", 0.75, 0.0),
        ("50pct_shrinking_vram", 0.50, 0.5),
    ]

    results = {"wikitext2_ppl_4bit": wt_ppl, "sweep": {}}
    for cfg_name, budget_pct, shrink in configs:
        cap = int(total_experts * budget_pct)
        results["sweep"][cfg_name] = {}
        print(f"\n================ {cfg_name} (cap={cap}, shrink={shrink}/step) ================")
        for name, traces in [("wikitext2", wt_traces), ("gsm8k", gsm_traces), ("humaneval", code_traces)]:
            res_list = []
            print(f"--- {name} ---")
            for pol in ["lru", "lfu", "naive_prefetch", "cost_aware", "cost_aware_minimax"]:
                r = run_policy(traces, cap, transfer_ms, pol, shrink_per_step=shrink)
                res_list.append(r)
                print(f"{pol:<16} | Hit%: {r['hit_rate_pct']:>5.1f}% | Stall: {r['total_stall_ms']:>7.1f} ms | FalsePref: {r['false_prefetches']}")
            results["sweep"][cfg_name][name] = res_list

    out_file = ROOT_DIR / "results" / "real_benchmark_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWikiText-2 4-bit Perplexity: {wt_ppl}")
    print(f"Saved real benchmark results to {out_file}")


if __name__ == "__main__":
    main()
