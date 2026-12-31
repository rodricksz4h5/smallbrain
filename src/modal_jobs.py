"""Jobs on Modal (private workspace). Everything lives in the volume smallbrain-tmp, which is deleted before the deadline.
modal run --detach src/modal_jobs.py::ACTION --args"""
import json, os, subprocess, sys, time
import modal
app = modal.App("smallbrain-tmp"); vol = modal.Volume.from_name("smallbrain-tmp", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.32.0", "transformers==5.19.*", "peft==0.22.*", "accelerate")
train_image = modal.Image.debian_slim(python_version="3.13").pip_install("torch==2.11.0", "transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0", "kernels", "triton", "einops", "safetensors")   # the versions that trained rounds 1 to 3 on Kaggle
V, K = "/v", dict(image=image.env({"VLLM_USE_FLASHINFER_SAMPLER": "0"}), volumes={"/v": vol}, retries=0)
def sh(c, **e):
    print("$", c, flush=True); subprocess.run(["bash", "-o", "pipefail", "-c", c], check=True, env={**os.environ, "PYTHONUTF8": "1", **e})
def fresh():
    """A reused machine keeps old files and an old view of the volume: clear both."""
    vol.reload(); subprocess.run("rm -rf /tmp/r /tmp/m /tmp/o /tmp/weights /tmp/t", shell=True)
@app.function(cpu=4, memory=20000, timeout=1500, **K)
def base():
    os.makedirs("/tmp/w/logs", exist_ok=True); sh(f"cd /tmp/w && python {V}/code/make_text_only.py /tmp/full /tmp/base && sha256sum /tmp/base/model.safetensors && mkdir -p {V}/base && cp /tmp/base/* {V}/base/"); vol.commit()
def _test(name, limit, inputs):
    fresh(); w, o = "/tmp/weights", f"{V}/out/{name}"; os.makedirs(w); os.makedirs(o, exist_ok=True); os.symlink(f"{V}/base", w + "/base"); sh(f"cp -r {V}/adapters/{name.split('@')[0]} {w}/adapter; nvidia-smi -L")
    try: sh(f"python -u {V}/code/solve_fast.py --input {V}/code/{inputs} --output-dir /tmp/o --weights-dir {w} 2>&1 | grep --line-buffered -avE 'it/s|Capturing|^$'", SB_VOTE_LIMIT_S=str(limit), HF_HUB_OFFLINE="1")
    finally: sh(f"cp /tmp/o/* {o}/ || true"); vol.commit()
@app.function(gpu="A10G", cpu=4, memory=16000, timeout=7300, **K)
def test(name: str, limit: int = 3000, inputs: str = "probe_inputs.jsonl"): _test(name, limit, inputs)
@app.function(gpu="A100", cpu=4, memory=24000, timeout=7300, **K)
def test_a100(name: str, limit: int = 1800, inputs: str = "probe_inputs.jsonl"): _test(name, limit, inputs)
@app.function(gpu="A100", cpu=4, memory=24000, timeout=9000, **K)
def selfgen(adapter: str, budget: int = 5400, shard: str = "0/1", pool: str = "pool_r4.jsonl"):
    fresh(); os.makedirs(f"{V}/self", exist_ok=True); sh(f"python {V}/code/merge_lora.py {V}/base {V}/adapters/{adapter} /tmp/m")
    p = subprocess.Popen(f"set -o pipefail; python -u {V}/code/self_gen.py {V}/code/{pool} {V}/self/{adapter}_{pool[:-6]}_{shard[0]}.jsonl {budget} /tmp/m {V}/code/train.json {V}/code {shard} 2>&1 | grep --line-buffered -avE 'it/s|Capturing|^$'", shell=True, executable="/bin/bash")
    while p.poll() is None: time.sleep(120); vol.commit()          # keeps finished puzzles if the job stops
    vol.commit(); print("exit", p.returncode); assert p.returncode == 0, "job failed"
@app.function(gpu="A100", cpu=4, memory=24000, timeout=14400, **{**K, "image": train_image})
def train(name: str, data: str, extra: str = "--lr 1e-4 --rank 16 --epochs 2", start: str = ""):
    fresh(); b = f"{V}/base"
    if start: sh(f"python {V}/code/merge_lora.py {V}/base {V}/adapters/{start} /tmp/m"); b = "/tmp/m"
    sh(f"python -u {V}/code/train.py --model {b} --train {V}/code/{data} --out /tmp/r --n 40000 --max-len 1400 --max-hours 3.5 --targets all-linear {extra} 2>&1 | stdbuf -oL tr '\\r' '\\n' | grep --line-buffered -aE 'loss|stats|Error|100%|peak|written'", SB_PROMPT=f"{V}/code/train.json")
    sh(f"mkdir -p {V}/runs/{name} && cp -r /tmp/r/adapter /tmp/r/logs {V}/runs/{name}/ ; mkdir -p {V}/adapters/{name} && cp /tmp/r/adapter/adapter_* {V}/adapters/{name}/"); vol.commit()
@app.function(gpu="H100", cpu=8, memory=60000, timeout=5400, **K)
def teacher(model: str, budget: int = 2700, pool: str = "pool_r4.jsonl", n: str = "4", shard: str = "0/1"):
    """Verified solutions from a large open model, same script as self-practice but with the teacher prompt."""
    fresh(); from huggingface_hub import snapshot_download
    snapshot_download(model, local_dir="/tmp/t", max_workers=16); os.makedirs(f"{V}/self", exist_ok=True)
    kw = json.dumps(dict(limit_mm_per_prompt={"image": 0, "video": 0}, enable_prefix_caching=False, gdn_prefill_backend="triton"))
    p = subprocess.Popen(f"set -o pipefail; python -u {V}/code/self_gen.py {V}/code/{pool} {V}/self/teacher_{model.split('/')[-1]}_{shard[0]}.jsonl {budget} /tmp/t {V}/code/teacher.json {V}/code {shard} 2>&1 | grep --line-buffered -avE 'it/s|Capturing|^$'", shell=True, executable="/bin/bash", env={**os.environ, "SELF_N": n, "SELF_LLM": kw, "SELF_BLOCK": "1024", "VLLM_USE_DEEP_GEMM": "0"}         # both settings avoid kernels that need the CUDA compiler
    )
    while p.poll() is None: time.sleep(120); vol.commit()
    vol.commit(); print("exit", p.returncode); assert p.returncode == 0, "job failed"
@app.function(gpu="A100", cpu=4, memory=24000, timeout=10800, **{**K, "image": train_image})
def pairs(name: str, data: str, start: str = "r2b", extra: str = ""):
    fresh(); sh(f"python {V}/code/merge_lora.py {V}/base {V}/adapters/{start} /tmp/m")
    sh(f"python -u {V}/code/train_pairs.py --model /tmp/m --train {V}/data/{data} --out /tmp/r {extra} 2>&1 | stdbuf -oL tr '\\r' '\\n' | grep --line-buffered -aE '^rows|^step|rror|peak|written|limit'", SB_PROMPT=f"{V}/code/train.json")
    sh(f"mkdir -p {V}/runs/{name} {V}/adapters/{name} && cp -r /tmp/r/logs /tmp/r/adapter {V}/runs/{name}/ && python {V}/code/average_adapters.py --sum {V}/adapters/{name} {V}/adapters/{start} /tmp/r/adapter"); vol.commit()
@app.function(cpu=0.25, memory=512, timeout=14400, image=modal.Image.debian_slim(python_version="3.12"), volumes={"/v": vol}, retries=0)
def after(call_id: str, name: str, limit: int = 3000, l4: bool = False):
    """Waits for a training job, then starts the voting test; runs on Modal, so it needs no laptop."""
    modal.FunctionCall.from_id(call_id).get(); vol.reload(); assert os.path.exists(f"{V}/adapters/{name}/adapter_model.safetensors"), "no adapter"
    c = test_l4.spawn(name=name, limit=limit, inputs="probe_inputs.jsonl") if l4 else test.spawn(name=name, limit=limit); print("started test", name, c.object_id, flush=True); c.get(); return "tested " + name
@app.function(gpu="L4", cpu=4, memory=16000, timeout=7300, **K)
def test_l4(name: str, limit: int = 1200, inputs: str = "final_inputs.jsonl"): _test(name, limit, inputs)      # same GPU generation as the organisers' RTX 4000 Ada
@app.function(cpu=0.25, memory=1024, timeout=28800, image=modal.Image.debian_slim(python_version="3.12"), volumes={"/v": vol}, retries=0)
def chain(name: str, start: str, pool: str, limit: int = 2050):
    """Practice, pairs, training and test one after the other, without a laptop. Any failure stops the chain."""
    selfgen.remote(adapter=start, budget=7000, shard="0/1", pool=pool); vol.reload()
    sh(f"cd {V}/code && python build_pairs.py {V}/self/{start}_{pool[:-6]}_0.jsonl {V}/data/pairs_{name}.jsonl"); vol.commit()
    assert sum(1 for _ in open(f"{V}/data/pairs_{name}.jsonl")) > 1500, "too few pairs"
    pairs.remote(name=name, data=f"pairs_{name}.jsonl", start=start, extra="--lr 5e-5"); test.remote(name=name, limit=limit); print("CHAIN DONE", name, flush=True)
@app.function(gpu="T4", cpu=4, memory=24000, timeout=2700, **{**K, "image": train_image})
def t4_check(data: str = "pairs_r8.jsonl", start: str = "r5a", hours: str = "0.33"):
    """Speed and memory of stage 4 training on the GPU that Kaggle gives for free."""
    fresh(); sh(f"nvidia-smi -L; python {V}/code/merge_lora.py {V}/base {V}/adapters/{start} /tmp/m")
    sh(f"python -u {V}/code/train_pairs.py --model /tmp/m --train {V}/data/{data} --out /tmp/r --lr 5e-5 --max-hours {hours} 2>&1 | stdbuf -oL tr '\\r' '\\n' | grep --line-buffered -aE '^rows|^step|rror|peak|written|limit'", SB_PROMPT=f"{V}/code/train.json")
