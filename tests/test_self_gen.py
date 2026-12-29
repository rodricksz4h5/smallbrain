"""self_gen.py with a fake vLLM: correct attempts are counted, shortest first, and a rerun continues where it stopped."""
import glob, json, os, random, subprocess, sys, tempfile
d = tempfile.mkdtemp(); R = [l for f in sorted(glob.glob(".cache/p4/*.jsonl")) for l in open(f, encoding="utf-8")]; random.Random(0).shuffle(R); R = R[:1200]
open(d + "/pool.jsonl", "w", encoding="utf-8").writelines(R); out = d + "/o.jsonl"
def run(b):
    r = subprocess.run([sys.executable, "data_gen/self_gen.py", d + "/pool.jsonl", out, str(b), "m", "prompts/train.json", glob.glob("starter_kit/*/")[0]], capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONPATH": "tests/fake_vllm_self", "FAKE_POOL": d + "/pool.jsonl"})
    assert r.returncode == 0, r.stderr[-1500:]; print(r.stdout.strip().split("\n")[0], "|", r.stdout.strip().split("\n")[-2][:90])
run(1e9); L = open(out, encoding="utf-8").readlines(); open(out, "w", encoding="utf-8").writelines(L[:700]); run(1e9)
X = [json.loads(l) for l in open(out, encoding="utf-8")]; q = [x["question"] for x in X]
bad = [x for x in X if x["correct"] != 3]; print("puzzles", len(X), "not 3 of 8:", len(bad), [(x["family"], x["answer"]) for x in bad[:4]])
assert len(q) == len(set(q)) == 1200 and not bad and all(x["n_tokens"] == [7, 8, 9] and len(x["wrong"]) == 3 and x["wrong"][0]["text"].endswith("zzz") for x in X); print("SELF GEN OK")
