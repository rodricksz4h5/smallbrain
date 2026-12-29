"""submission/solve_fast.py on CPU with a fake vLLM: normal run, crash, hang at start, death in round 3; the fallback uses a tiny real model."""
import concurrent.futures as cf, csv, json, os, subprocess, sys, tempfile
s = open("submission/solve_fast.py", encoding="utf-8").read()
def sub(a, b):
    global s
    assert s.count(a) == 1, a; s = s.replace(a, b)
sub("run_transformers(rows, t0):\n    tok, model = load_model(0)", "run_transformers(rows, t0):\n    tok, model = load_model('cpu')"); sub("DTYPE = torch.float16", "DTYPE = torch.float32")
sub("MAX_NEW_TOKENS = 1024 ", "MAX_NEW_TOKENS = 1024 if '--vllm-worker' in sys.argv else 4 "); sub("VLLM_FIRST_S = 40 * 60", "VLLM_FIRST_S = 35 if os.environ['FAKE_VLLM'] == 'hang_round0' else 900"); sub("MAX_VOTES = 40", "MAX_VOTES = 3 if os.environ['FAKE_VLLM'] != 'die_round2' else 5")
sub("VLLM_START_S = 20 * 60", "VLLM_START_S = 25 if os.environ['FAKE_VLLM'] == 'hang' else 900")
sub("torch.cuda.is_bf16_supported(including_emulation=False)", "False")
def one(mode):
    d = tempfile.mkdtemp(); p = d + "/solve.py"; open(p, "w", encoding="utf-8").write(s); os.makedirs(d + "/w"); 
    import shutil; shutil.copytree(".cache/tiny35/base", d + "/w/base"); mode != "crash" and shutil.copytree(".cache/reh_ta/adapter", d + "/w/adapter")
    open(d + "/in.jsonl", "w").write("\n".join(json.dumps({"id": f"q{i}", "question": f"Puzzle {i}"}) for i in range(4)))
    r = subprocess.run([sys.executable, p, "--input", d + "/in.jsonl", "--output-dir", d + "/out", "--weights-dir", d + "/w"], capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "FAKE_VLLM": mode, "PYTHONPATH": os.path.abspath("tests/fake_vllm")})
    assert r.returncode == 0, (mode, r.stdout[-900:], r.stderr[-1500:])
    A = {x["id"]: x["answer"] for x in csv.DictReader(open(d + "/out/predictions.csv", encoding="utf-8"))}; I = json.load(open(d + "/out/run_info.json"))
    v = subprocess.run([sys.executable, "starter_kit/small_brain_big_reasoning_starter_kit/validate.py", d + "/out/predictions.csv", d + "/in.jsonl", d + "/out/generations.jsonl"], capture_output=True, text=True)
    assert sorted(os.listdir(d + "/out")) == ["generations.jsonl", "predictions.csv", "run_info.json"], os.listdir(d + "/out"); assert mode == "crash" or ("merged" in r.stdout and I["adapter_params_before_merge"] > 0), r.stdout
    return mode, I["engine"], I["rounds"], A, v.returncode, v.stdout.strip().split("\n")[-1]
with cf.ThreadPoolExecutor(6) as ex: R = {r[0]: r for r in ex.map(one, ["ok", "crash", "hang", "die_round2", "hang_round0", "crash_once"])}
for r in R.values(): print(r)
assert R["ok"][1:3] == ("vllm", 3) and R["ok"][3] == {"q0": "7", "q1": "a1", "q2": "a2", "q3": "a3"}
assert R["die_round2"][1:3] == ("vllm", 2) and R["die_round2"][3]["q0"] == "5"
assert R["crash"][1:3] == R["hang"][1:3] == R["hang_round0"][1:3] == ("transformers", 3) and all(r[4] == 0 for r in R.values())
assert R["crash_once"][1:4] == R["ok"][1:4]
print("ALL OK")
