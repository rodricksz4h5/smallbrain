"""Average several LoRA adapters of the same base into one adapter (same effect as averaging the merged models).
The averaged update is stored exactly by stacking the A and B matrices, so its rank is the sum of the ranks.
python src/average_adapters.py OUT ADAPTER ADAPTER [...]
python src/average_adapters.py --sum OUT FIRST SECOND     (SECOND was trained on top of FIRST: their updates are added)"""
import json, os, shutil, sys, torch
from safetensors.torch import load_file, save_file
add = sys.argv[1] == "--sum"; out, *src = sys.argv[2 if add else 1:]; assert len(src) > 1; K = 1 if add else len(src)
C = [json.load(open(f"{d}/adapter_config.json")) for d in src]; W = [load_file(f"{d}/adapter_model.safetensors") for d in src]
assert all(w.keys() == W[0].keys() for w in W) and all(c["peft_type"] == "LORA" and not any(c.get(k) for k in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern")) for c in C)
T = {}
for k in W[0]:
    if ".lora_A." in k: T[k] = torch.cat([w[k].float() for w in W], 0).contiguous()
    else: T[k] = torch.cat([w[k].float() * (c["lora_alpha"] / c["r"] / K) for w, c in zip(W, C)], 1).contiguous()
os.makedirs(out, exist_ok=True); save_file(T, f"{out}/adapter_model.safetensors", metadata={"format": "pt"})
r = sum(c["r"] for c in C); json.dump({**C[0], "r": r, "lora_alpha": r}, open(f"{out}/adapter_config.json", "w"), indent=2)
print("added" if add else "averaged", len(src), "adapters, rank", r)
