"""The averaged adapter must equal the mean of the separately merged models."""
import glob, json, shutil, subprocess, sys, torch
from safetensors.torch import load_file, save_file
ns = {"__name__": "x"}; exec(compile(open("submission/solve_fast.py", encoding="utf-8").read(), "f", "exec"), ns)
D = []
for i in range(3):
    d = f".cache/av{i}"; shutil.rmtree(d, ignore_errors=True); shutil.copytree(".cache/reh_ta/adapter", d); torch.manual_seed(i)
    save_file({k: torch.randn_like(v) * .1 for k, v in load_file(d + "/adapter_model.safetensors").items()}, d + "/adapter_model.safetensors"); D.append(d)
subprocess.run([sys.executable, "src/average_adapters.py", ".cache/av"] + D, check=True)
b = ".cache/av_base"; shutil.rmtree(b, ignore_errors=True); shutil.copytree(".cache/tiny35/base", b)
save_file({k: v.float() for k, v in load_file(b + "/model.safetensors").items()}, b + "/model.safetensors")       # float32, so rounding does not hide errors
M = [load_file(ns["merge_adapter"](b, d, d + "_m") + "/model.safetensors") for d in D + [".cache/av"]]
e = max(float((sum(m[k] for m in M[:3]) / 3 - M[3][k]).abs().max()) for k in M[3]); c = max(float((M[0][k] - M[3][k]).abs().max()) for k in M[3])
print("largest error", e, "| size of the updates", c); assert e < 1e-5 < c; print("AVERAGE OK")
subprocess.run([sys.executable, "src/average_adapters.py", "--sum", ".cache/avs", D[0], D[1]], check=True)
S = load_file(ns["merge_adapter"](b, ".cache/avs", ".cache/avs_m") + "/model.safetensors"); B = load_file(b + "/model.safetensors")
e = max(float((M[0][k] + M[1][k] - B[k] - S[k]).abs().max()) for k in S); print("largest error of the sum", e); assert e < 1e-5; print("SUM OK")
