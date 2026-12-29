"""Jobs on Modal (private workspace). Everything lives in the volume smallbrain-tmp, which is deleted before the deadline.
modal run --detach src/modal_jobs.py::ACTION --args"""
import json, os, subprocess, sys, time
import modal
app = modal.App("smallbrain-tmp"); vol = modal.Volume.from_name("smallbrain-tmp", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.32.0", "transformers==5.19.*", "peft==0.22.*", "accelerate")
V, K = "/v", dict(image=image, volumes={"/v": vol}, retries=0)
def sh(c, **e):
    print("$", c, flush=True); subprocess.run(c, shell=True, check=True, env={**os.environ, "PYTHONUTF8": "1", **e})
@app.function(cpu=4, memory=20000, timeout=1500, **K)
def base():
    os.makedirs("/tmp/w/logs", exist_ok=True); sh(f"cd /tmp/w && python {V}/code/make_text_only.py /tmp/full /tmp/base && sha256sum /tmp/base/model.safetensors && mkdir -p {V}/base && cp /tmp/base/* {V}/base/"); vol.commit()
def _test(name, limit, inputs):
    w, o = "/tmp/weights", f"{V}/out/{name}"; os.makedirs(w); os.makedirs(o, exist_ok=True); os.symlink(f"{V}/base", w + "/base"); sh(f"cp -r {V}/adapters/{name.split('@')[0]} {w}/adapter; nvidia-smi -L")
    try: sh(f"python -u {V}/code/solve_fast.py --input {V}/code/{inputs} --output-dir /tmp/o --weights-dir {w} 2>&1 | grep -avE 'it/s|Capturing|^$'", SB_VOTE_LIMIT_S=str(limit), HF_HUB_OFFLINE="1")
    finally: sh(f"cp /tmp/o/* {o}/ || true"); vol.commit()
@app.function(gpu="A10G", cpu=4, memory=16000, timeout=7300, **K)
def test(name: str, limit: int = 3000, inputs: str = "probe_inputs.jsonl"): _test(name, limit, inputs)
@app.function(gpu="A100", cpu=4, memory=24000, timeout=7300, **K)
def test_a100(name: str, limit: int = 1800, inputs: str = "probe_inputs.jsonl"): _test(name, limit, inputs)
@app.function(gpu="A100", cpu=4, memory=24000, timeout=9000, **K)
def selfgen(adapter: str, budget: int = 5400):
    os.makedirs(f"{V}/self", exist_ok=True); sh(f"python {V}/code/merge_lora.py {V}/base {V}/adapters/{adapter} /tmp/m")
    p = subprocess.Popen(f"python -u {V}/code/self_gen.py {V}/code/pool_r4.jsonl {V}/self/{adapter}.jsonl {budget} /tmp/m {V}/code/train.json {V}/code 2>&1 | grep -avE 'it/s|Capturing|^$'", shell=True)
    while p.poll() is None: time.sleep(120); vol.commit()          # keeps finished puzzles if the job stops
    vol.commit(); print("exit", p.returncode)
@app.function(gpu="A100", cpu=4, memory=24000, timeout=14400, **K)
def train(name: str, data: str, extra: str = "--lr 1e-4 --rank 16 --epochs 2", start: str = ""):
    b = f"{V}/base"
    if start: sh(f"python {V}/code/merge_lora.py {V}/base {V}/adapters/{start} /tmp/m"); b = "/tmp/m"
    try: sh(f"python -u {V}/code/train.py --model {b} --train {V}/code/{data} --out /tmp/r --n 40000 --max-len 1400 --max-hours 3.5 --targets all-linear {extra} 2>&1 | tr '\\r' '\\n' | grep -aE 'loss|stats|Error|100%|peak|written'", SB_PROMPT=f"{V}/code/train.json")
    finally: sh(f"mkdir -p {V}/runs/{name} && cp -r /tmp/r/adapter /tmp/r/logs {V}/runs/{name}/ ; mkdir -p {V}/adapters/{name} && cp /tmp/r/adapter/adapter_* {V}/adapters/{name}/"); vol.commit()
