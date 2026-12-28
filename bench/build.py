"""Build bench/probe.jsonl (labels) and bench/probe_inputs.jsonl. python bench/build.py"""
import json, random, sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
import harder, unseen
H = os.path.dirname(os.path.abspath(__file__)); KIT = os.path.join(H, "..", "starter_kit", "small_brain_big_reasoning_starter_kit")
rows = []; N = 40
dev = [json.loads(l) for l in open(f"{KIT}/data/dev.jsonl", encoding="utf-8")]; rr = random.Random(7)
for f in harder.FAMILIES:
    for x in rr.sample([d for d in dev if d["family"] == f], N): rows.append({**{k: x[k] for k in ("family", "answer_type", "question", "answer")}, "split": "seen"})
def make(job):
    sp, f = job; g = (harder if sp == "harder" else unseen).FAMILIES[f]
    r = random.Random(f"probe-v1-{sp}-{f}"); seen, out = set(), []
    while len(out) < N:
        q, a, ty = g(r)
        if q not in seen:
            seen.add(q); out.append(dict(family=f, answer_type=ty, question=q + " " + harder.HINT[ty], answer=str(a), split=sp))
    return out


if __name__ != "__main__":
    rows = []
else:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        for o in ex.map(make, [("harder", f) for f in harder.FAMILIES] + [("unseen", f) for f in unseen.FAMILIES]): rows += o
    for i, x in enumerate(rows): x["id"] = f"p{i:05d}"
    with open(f"{H}/probe.jsonl", "w", encoding="utf-8", newline="\n") as a, open(f"{H}/probe_inputs.jsonl", "w", encoding="utf-8", newline="\n") as b:
        for x in rows: a.write(json.dumps(x, ensure_ascii=False) + "\n"); b.write(json.dumps({"id": x["id"], "question": x["question"]}, ensure_ascii=False) + "\n")
    print(len(rows), "puzzles")
