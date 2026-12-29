"""merge_adapter in solve_fast.py must give the same weights as peft's own merge (tiny model with a random, non-zero adapter)."""
import shutil, torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM as M
from peft import PeftModel
ns = {"__name__": "x"}; exec(compile(open("submission/solve_fast.py", encoding="utf-8").read(), "f", "exec"), ns)
b, a, o = ".cache/tiny35/base", ".cache/tm_adapter", ".cache/tm_out"
shutil.rmtree(a, ignore_errors=True); shutil.copytree(".cache/reh_ta/adapter", a); torch.manual_seed(0)
save_file({k: torch.randn_like(v) * .1 for k, v in load_file(a + "/adapter_model.safetensors").items()}, a + "/adapter_model.safetensors")
ns["merge_adapter"](b, a, o)
x = M.from_pretrained(o, dtype=torch.float32).state_dict(); y = PeftModel.from_pretrained(M.from_pretrained(b, dtype=torch.float32), a).merge_and_unload().state_dict(); z = M.from_pretrained(b, dtype=torch.float32).state_dict()
assert x.keys() == y.keys()
d = max(float((x[k] - y[k].to(torch.bfloat16).float()).abs().max()) for k in x)       # the file stores bf16
c = sum(bool((x[k] != z[k]).any()) for k in x)
print("largest difference from peft", d, "| tensors changed", c, "of", len(x)); assert d < 1e-5 and c > 5; print("MERGE OK")
