"""Builds kaggle/smallbrain_upload.zip (upload as a PRIVATE Kaggle dataset) and kaggle/01_bakeoff.ipynb."""
import json, os, zipfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); K = f"{R}/starter_kit/small_brain_big_reasoning_starter_kit"
with zipfile.ZipFile(f"{R}/kaggle/smallbrain_upload.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d, _, fs in os.walk(K):
        for f in fs:
            if "__pycache__" not in d: z.write(f"{d}/{f}", "kit/" + os.path.relpath(f"{d}/{f}", K).replace("\\", "/"))
    for f in ("probe.jsonl", "probe_inputs.jsonl"): z.write(f"{R}/bench/{f}", f"bench/{f}")
    z.write(f"{R}/kaggle/bakeoff.py", "bakeoff.py")
C = lambda s: dict(cell_type="code", metadata={}, source=s, outputs=[], execution_count=None)
cells = [dict(cell_type="markdown", metadata={}, source="# 01 Base-model comparison\nSettings: Accelerator **GPU T4 x2**, Internet **On**, attach the private dataset made from `smallbrain_upload.zip`. Then Save Version → Save & Run All."),
 C("# Stop at once if the session is missing internet or a GPU\nimport socket, subprocess\nsocket.create_connection(('pypi.org', 443), timeout=10).close()\ng = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout\nprint(g); assert 'GPU 0' in g, 'no GPU'"),
 C("!pip install -q -U 'transformers>=5.19' accelerate\n!nvidia-smi -L"),
 C("import glob, os, shutil, zipfile\nW='/kaggle/working/sb'\nif not os.path.exists(W):\n    h=glob.glob('/kaggle/input/**/bakeoff.py', recursive=True)\n    if h: shutil.copytree(os.path.dirname(h[0]), W)\n    else: zipfile.ZipFile(glob.glob('/kaggle/input/**/smallbrain_upload.zip', recursive=True)[0]).extractall(W)\nprint(os.listdir(W))"),
 C("# 2-minute smoke test first: a failure here costs almost no quota\n!python $W/bakeoff.py --kit $W/kit --bench $W/bench --out /kaggle/working/smoke --limit 24".replace("$W", "/kaggle/working/sb")),
 C("!python /kaggle/working/sb/bakeoff.py --kit /kaggle/working/sb/kit --bench /kaggle/working/sb/bench --out /kaggle/working/bakeoff"),
 C("import glob\nfor f in sorted(glob.glob('/kaggle/working/bakeoff/*/score.txt')): print(open(f).read(), '\\n')")]
json.dump(dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")), nbformat=4, nbformat_minor=4), open(f"{R}/kaggle/01_bakeoff.ipynb", "w"), indent=1)
print(os.path.getsize(f"{R}/kaggle/smallbrain_upload.zip") // 1024, "KB")
