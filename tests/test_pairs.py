"""train_pairs.py on a tiny CPU model: at step 1 the preference loss is log 2 (model = starting model) and it falls with training;
the log-probabilities equal a direct calculation from full logits."""
import json, math, os, re, subprocess, sys, torch
sys.path.insert(0, "src"); from train_pairs import seq_logp
from transformers import AutoModelForCausalLM
R = [json.loads(l) for l in open("data/sft_r2.jsonl", encoding="utf-8")]; R = [r for r in R if len(r["question"]) + len(r["solution"]) < 450][:18]
with open(".cache/pairs.jsonl", "w", encoding="utf-8") as h:
    for i, r in enumerate(R): h.write(json.dumps(dict(question=r["question"], solution=r["solution"], **({} if i % 6 == 5 else dict(wrong=R[(i + 7) % 18]["solution"], wrong_cut=i % 4 == 0)))) + "\n")
m = AutoModelForCausalLM.from_pretrained(".cache/tiny35/base", dtype=torch.float32); ids = torch.randint(5, 900, (3, 24)); lab = ids.clone(); lab[:, :9] = -100; att = torch.ones_like(ids); ids[2, 20:] = 0; lab[2, 20:] = -100; att[2, 20:] = 0
a, n = seq_logp(m, ids, att, lab, False, torch.float16); L = m(input_ids=ids, attention_mask=att).logits.float().log_softmax(-1)
b = torch.stack([sum(L[i, j - 1, ids[i, j]] for j in range(24) if lab[i, j] != -100) for i in range(3)]); print("log-prob difference", float((a - b).abs().max())); assert (a - b).abs().max() < 1e-2 and n.tolist() == [15, 15, 11]
r = subprocess.run([sys.executable, "src/train_pairs.py", "--model", ".cache/tiny35/base", "--train", ".cache/pairs.jsonl", "--out", ".cache/pairs_out", "--device", "cpu", "--lr", "5e-3", "--epochs", "4", "--micro", "2", "--accum", "3"], capture_output=True, text=True, encoding="utf-8", env={**os.environ, "OMP_NUM_THREADS": "4"})
print(r.stdout[-900:], r.stderr[-900:] if r.returncode else ""); assert r.returncode == 0
v = [float(x) for x in re.findall(r"'pref': ([\d.]+)", r.stdout)]; assert abs(v[0] - math.log(2)) < .02 and v[-1] < v[0] - .01, v; assert os.path.exists(".cache/pairs_out/adapter/adapter_model.safetensors"); print("PAIRS OK", v)
