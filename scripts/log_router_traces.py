import os
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"D:\hf_cache\hub"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"

import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "allenai/OLMoE-1B-7B-0924"

PROMPTS = {
    "code": "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
    "math": "Solve step by step: If a train travels at 80 km/h for 2.5 hours, and then 60 km/h for 1.5 hours, what is the total distance?",
    "prose": "In the late autumn of 1924, the small coastal town prepared for the longest winter in living memory.",
}

def main():
    print(f"HF_HOME set to: {os.environ['HF_HOME']}")
    print(f"Loading {MODEL_ID} (4-bit if bitsandbytes available, else auto device_map)...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    load_kwargs = {"device_map": "auto", "torch_dtype": torch.float16}
    try:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        print("Using 8-bit bitsandbytes quantization (forces real offloading on 8GB VRAM).")
    except Exception as e:
        print(f"bitsandbytes not used ({e}); falling back to float16 device_map='auto'.")

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    model.eval()

    # Attach forward hooks to MoE gate/router modules
    current_step_records = []
    hooks = []

    def make_hook(layer_idx: int):
        def hook_fn(module, inputs, output):
            # OLMoE gate outputs router logits: shape (batch * seq_len, num_experts)
            logits = output[0] if isinstance(output, tuple) else output
            last_token_logits = logits[-1].detach().float()
            probs = torch.softmax(last_token_logits, dim=-1)
            top_k = getattr(model.config, "num_experts_per_tok", 8)
            top_probs, top_indices = torch.topk(probs, k=top_k)
            entropy = float(-(probs * torch.log(probs.clamp_min(1e-9))).sum().item())
            current_step_records.append({
                "layer": layer_idx,
                "experts": top_indices.cpu().tolist(),
                "probs": [round(p, 4) for p in top_probs.cpu().tolist()],
                "entropy": round(entropy, 4),
            })
        return hook_fn

    for idx, layer in enumerate(model.model.layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            hooks.append(layer.mlp.gate.register_forward_hook(make_hook(idx)))

    print(f"Attached hooks to {len(hooks)} MoE router layers.")

    all_traces = {}
    max_new_tokens = 64

    for domain, prompt in PROMPTS.items():
        print(f"\nGenerating {max_new_tokens} tokens for domain: {domain}")
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        input_ids = inputs["input_ids"]
        domain_steps = []

        with torch.no_grad():
            for step in range(max_new_tokens):
                current_step_records.clear()
                outputs = model(input_ids=input_ids)
                next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=-1)
                domain_steps.append({
                    "step": step,
                    "layers": list(current_step_records),
                })

        all_traces[domain] = domain_steps

    for h in hooks:
        h.remove()

    out_dir = Path(r"D:\Decoding Memory Management\traces")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "olmoe_traces.json"
    with open(out_file, "w") as f:
        json.dump({
            "model": MODEL_ID,
            "num_layers": len(hooks),
            "num_experts": getattr(model.config, "num_experts", 64),
            "top_k": getattr(model.config, "num_experts_per_tok", 8),
            "traces": all_traces,
        }, f, indent=2)

    print(f"\nSaved routing traces to {out_file}")

if __name__ == "__main__":
    main()
