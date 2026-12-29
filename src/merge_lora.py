"""Merge a LoRA adapter into the text-only base, tensor by tensor; untouched tensors stay byte for byte the same.
python src/merge_lora.py BASE_DIR ADAPTER_DIR OUT_DIR"""
import glob, hashlib, json, os, re, shutil, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file
B, A, O = sys.argv[1:4]; os.makedirs(O, exist_ok=True)
cfg = json.load(open(f"{A}/adapter_config.json")); assert cfg["peft_type"] == "LORA" and not cfg.get("use_dora") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern") and not cfg.get("fan_in_fan_out")
scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
lora = {}
with safe_open(f"{A}/adapter_model.safetensors", "pt") as h:
    for k in h.keys():
        m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", k); assert m, k
        lora.setdefault(m[1], {})[m[2]] = h.get_tensor(k).float()
T, used = {}, set()
norm = lambda k: k.replace("model.language_model.", "model.")
for f in sorted(glob.glob(f"{B}/*.safetensors")):
    with safe_open(f, "pt") as h:
        for k in h.keys():
            t = h.get_tensor(k); m = norm(k)[:-len(".weight")] if k.endswith(".weight") else None
            if m in lora:
                t = (t.float() + scale * (lora[m]["B"] @ lora[m]["A"])).to(t.dtype); used.add(m)
            T[k] = t
assert used == set(lora), sorted(set(lora) - used)[:5]
n = sum(t.numel() for t in T.values()); assert n < 2e9
save_file(T, f"{O}/model.safetensors", metadata={"format": "pt"})
for f in glob.glob(f"{B}/*"):
    if not f.endswith(".safetensors") and os.path.isfile(f): shutil.copy(f, O)
print(json.dumps(dict(merged_layers=len(used), scale=scale, parameters=n, sha256=hashlib.file_digest(open(f"{O}/model.safetensors", "rb"), "sha256").hexdigest())))
