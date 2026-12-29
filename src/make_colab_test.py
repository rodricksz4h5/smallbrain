"""Builds teammate/colab_test.ipynb and, when adapters are given, colab_test.zip (script, puzzles without answers, adapters).
python src/make_colab_test.py [NAME=ADAPTER_DIR ...]   names are tested in this order"""
import ast, json, os, sys, zipfile
A = dict(a.split("=", 1) for a in sys.argv[1:]); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
C1 = r'''# 1. Connect Google Drive and check the GPU
from google.colab import drive
drive.mount('/content/drive')
import os, subprocess, zipfile, json, time, shutil, glob
g = subprocess.run('nvidia-smi -L', shell=True, capture_output=True, text=True).stdout; print(g)
assert 'GPU' in g, 'STOP: Runtime > Change runtime type > T4 GPU, then run again'
D = '/content/drive/MyDrive/smallbrain_test'; os.makedirs(D, exist_ok=True)
assert os.path.exists(D + '/colab_test.zip'), 'STOP: put colab_test.zip in the Drive folder smallbrain_test, then run this box again'
shutil.rmtree('/content/t', ignore_errors=True); zipfile.ZipFile(D + '/colab_test.zip').extractall('/content/t'); print('FILES OK', os.listdir('/content/t'))'''
C2 = r'''# 2. Install the same vLLM version as the organisers, and download the base model (about 5 minutes)
!pip install -q uv
!uv venv -q --clear /content/v --python 3.12
!uv pip install -q --python /content/v/bin/python "vllm==0.32.0" "transformers==5.19.*" "peft==0.22.*" accelerate 2>&1 | tail -4
t = subprocess.run(['/content/v/bin/python', '-c', 'import torch,vllm;assert torch.cuda.is_available();print("VLLM OK",vllm.__version__)'], capture_output=True, text=True); print(t.stdout, t.stderr[-1500:]); assert 'VLLM OK' in t.stdout
os.makedirs('/content/t/logs', exist_ok=True)
r = subprocess.run('cd /content/t && /content/v/bin/python make_text_only.py /content/full /content/base && rm -rf /content/full', shell=True, capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-800:] if r.returncode else ''); assert r.returncode == 0
print('MODEL READY')'''
C3 = r'''# 3. Test each model. Results are saved in Drive after each one; if Colab stops, run all boxes again and finished models are skipped
for name in json.load(open('/content/t/order.json')):
    o = f'{D}/{name}'
    if os.path.exists(o + '/run_info.json'): print(name, 'already done'); continue
    w = f'/content/w_{name}'; shutil.rmtree(w, ignore_errors=True); os.makedirs(w); os.symlink('/content/base', w + '/base'); shutil.copytree(f'/content/t/adapters/{name}', w + '/adapter')
    tmp = f'/content/out_{name}'; os.makedirs(tmp, exist_ok=True)
    p = subprocess.Popen(f'/content/v/bin/python -u /content/t/solve_fast.py --input /content/t/probe_inputs.jsonl --output-dir {tmp} --weights-dir {w} > {tmp}/log.txt 2>&1', shell=True, env={**os.environ, 'SB_VOTE_LIMIT_S': '3600', 'HF_HUB_OFFLINE': '1'})
    while p.poll() is None:
        time.sleep(60); l = [x for x in open(tmp + '/log.txt', errors='replace') if 'round' in x or 'Error' in x]; print(time.strftime('%H:%M'), name, l[-1].strip()[:150] if l else 'starting (about 10 minutes)', flush=True)
    os.makedirs(o, exist_ok=True); [shutil.copy(f, o) for f in sorted(glob.glob(tmp + '/*'), key=lambda f: 'run_info' in f) if os.path.isfile(f)]
    print(name, 'exit code', p.returncode, '- saved to Drive')
drive.flush_and_unmount(); print('ALL FINISHED')'''
for c in (C1, C2, C3): ast.parse("\n".join(l for l in c.split("\n") if not l.startswith("!")))
cell = lambda s: dict(cell_type="code", metadata={}, source=s, outputs=[], execution_count=None)
json.dump(dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU", colab=dict(gpuType="T4"), kernelspec=dict(name="python3", display_name="Python 3")), cells=[{**cell(c), "id": f"b{i}"} for i, c in enumerate((C1, C2, C3))]), open("teammate/colab_test.ipynb", "w"), indent=1)
if A:
    with zipfile.ZipFile("teammate/colab_test.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write("submission/solve_fast.py", "solve_fast.py"); z.write("src/make_text_only.py", "make_text_only.py"); z.write("bench/probe_inputs.jsonl", "probe_inputs.jsonl"); z.writestr("order.json", json.dumps(list(A)))
        for n, d in A.items():
            for f in ("adapter_config.json", "adapter_model.safetensors"): z.write(f"{d}/{f}", f"adapters/{n}/{f}")
    print("zip MB", os.path.getsize("teammate/colab_test.zip") >> 20, list(A))
print("notebook ok")
