"""Zero-shot comparison of base models on our probe set, using the organisers' solve.py and evaluate.py unchanged.
One model per GPU at a time. Resumable: a model with a finished result is skipped.
  python bakeoff.py --kit KIT_DIR --bench BENCH_DIR --out OUT_DIR [--models a,b] [--limit N]"""
import argparse, json, os, queue, subprocess, sys, threading, time
MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3.5-2B", "LiquidAI/LFM3-1.7B", "Qwen/Qwen2.5-1.5B-Instruct"]
ap = argparse.ArgumentParser()
for a in ("kit", "bench", "out"): ap.add_argument("--" + a, required=True)
ap.add_argument("--models", default=",".join(MODELS)); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--gpus", type=int, default=0); ap.add_argument("--cache", default="/tmp/models")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
rows = [json.loads(l) for l in open(f"{A.bench}/probe.jsonl", encoding="utf-8")]
if A.limit: rows = rows[::max(1, len(rows) // A.limit)][:A.limit]
lab, inp = f"{A.out}/labels.jsonl", f"{A.out}/inputs.jsonl"
with open(lab, "w") as f, open(inp, "w") as g:
    for r in rows: f.write(json.dumps(r) + "\n"); g.write(json.dumps({"id": r["id"], "question": r["question"]}) + "\n")
todo = queue.Queue()
for m in A.models.split(","): todo.put(m)


def one(m, gpu):
    from huggingface_hub import snapshot_download
    o = f"{A.out}/{m.split('/')[-1]}"; w = f"{A.cache}/{m.split('/')[-1]}"
    if os.path.exists(f"{o}/score.txt"): return
    os.makedirs(o, exist_ok=True)
    snapshot_download(m, local_dir=f"{w}/base", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false"}
    t = time.time()
    with open(f"{o}/run.log", "w") as log:
        rc = subprocess.run([sys.executable, f"{A.kit}/solve.py", "--input", inp, "--output-dir", o, "--weights-dir", w], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc: print(f"[gpu{gpu}] {m} FAILED:\n" + open(f"{o}/run.log").read()[-1500:], flush=True); return
    s = subprocess.run([sys.executable, f"{A.kit}/evaluate.py", f"{o}/predictions.csv", lab, "--details"], env=env, capture_output=True, text=True)
    i = json.load(open(f"{o}/run_info.json"))
    G = [json.loads(l) for l in open(f"{o}/generations.jsonl")]
    head = (f"{m}: params {i['n_params']/1e9:.3f}B {'OK' if i['n_params'] <= 2e9 else 'OVER LIMIT'} | {i['mean_generated_tokens']:.0f} tok/puzzle | "
            f"no ANSWER line {sum('ANSWER' not in g['text'].upper() for g in G)}/{len(rows)} | hit 1024 {sum(g['n_tokens'] >= 1024 for g in G)} | {time.time()-t:.0f}s")
    print(f"\n{head}\n{s.stdout}{s.stderr}", flush=True)
    if s.returncode == 0: open(f"{o}/score.txt", "w").write(head + "\n" + s.stdout)


def worker(gpu):
    while True:
        try: m = todo.get_nowait()
        except queue.Empty: return
        try: one(m, gpu)
        except Exception as e: print(f"[gpu{gpu}] {m} ERROR {e!r}", flush=True)


import torch
n = A.gpus or max(1, torch.cuda.device_count())
T = [threading.Thread(target=worker, args=(g,)) for g in range(n)]
[t.start() for t in T]; [t.join() for t in T]
