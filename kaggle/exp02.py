"""Prompt / precision screen: 10 puzzles per family. exp02.py ROOT OUT [limit_jobs]"""
import json,os,queue,subprocess,sys,threading,time,torch,collections as C
R,O=sys.argv[1:3]; J=[("Qwen/Qwen3.5-2B","brief","float16"),("Qwen/Qwen3.5-2B","shots","float16"),("Qwen/Qwen3.5-2B","base","float32"),("Qwen/Qwen3-1.7B","shots","float16"),("Qwen/Qwen3-1.7B","brief","float16"),("LiquidAI/LFM3-1.7B","base","float16"),("LiquidAI/LFM3-1.7B","shots","float16")]
os.makedirs(O,exist_ok=True); n=C.Counter(); rows=[]
for l in open(f"{R}/bench/probe.jsonl",encoding="utf-8"):
    r=json.loads(l); k=(r["split"],r["family"]); n[k]+=1
    if n[k]<=10: rows.append(r)
with open(f"{O}/labels.jsonl","w") as f, open(f"{O}/inputs.jsonl","w") as g:
    for r in rows: f.write(json.dumps(r)+"\n"); g.write(json.dumps({"id":r["id"],"question":r["question"]})+"\n")
from huggingface_hub import snapshot_download
for m in {j[0] for j in J}: snapshot_download(m,local_dir=f"/tmp/models/{m.split('/')[-1]}/base",allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])
Q=queue.Queue(); [Q.put(j) for j in J]
def work(gpu):
    while True:
        try: m,p,d=Q.get_nowait()
        except queue.Empty: return
        name=f"{m.split('/')[-1]}__{p}__{d}"; o=f"{O}/{name}"; os.makedirs(o,exist_ok=True); t=time.time()
        e={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"PYTHONUTF8":"1","SB_DTYPE":d}
        if p!="base": e["SB_PROMPT"]=f"{R}/prompts/{p}.json"
        with open(f"{o}/run.log","w") as lg: rc=subprocess.run([sys.executable,f"{R}/src/solve.py","--input",f"{O}/inputs.jsonl","--output-dir",o,"--weights-dir",f"/tmp/models/{m.split('/')[-1]}"],env=e,stdout=lg,stderr=subprocess.STDOUT).returncode
        if rc: print(name,"FAILED",open(f"{o}/run.log").read()[-1200:],flush=True); continue
        s=subprocess.run([sys.executable,f"{R}/kit/evaluate.py",f"{o}/predictions.csv",f"{O}/labels.jsonl"],env=e,capture_output=True,text=True)
        G=[json.loads(l) for l in open(f"{o}/generations.jsonl")]
        print(f"RESULT {name} | {' '.join(s.stdout.split())} | tok {sum(g['n_tokens'] for g in G)/len(G):.0f} | hit1024 {sum(g['n_tokens']>=1024 for g in G)}/{len(G)} | noANSWER {sum('ANSWER:' not in g['text'].upper() for g in G)} | {time.time()-t:.0f}s {s.stderr[-300:]}",flush=True)
T=[threading.Thread(target=work,args=(g,)) for g in range(torch.cuda.device_count())]; [t.start() for t in T]; [t.join() for t in T]
