"""Fresh final test: about 2,000 new puzzles (the size of the hidden test), used once to confirm the final model. python bench/build_final.py"""
import json, os, random, sys, collections as C
sys.path.insert(0, os.path.dirname(__file__)); import harder, unseen
H = os.path.dirname(os.path.abspath(__file__)); KIT = os.path.join(H, "..", "starter_kit", "small_brain_big_reasoning_starter_kit")
Q = lambda p: {json.loads(l)["question"] for l in open(p, encoding="utf-8")}
def make(job):
    sp, f, n = job; g = (harder if sp == "harder" else unseen).FAMILIES[f]; r = random.Random(f"final-v1-{sp}-{f}"); s, out = set(), []
    for _ in range(20000):
        q, a, ty = g(r); q += " " + harder.HINT[ty]
        if q not in s and q not in USED: s.add(q); out.append(dict(family=f, answer_type=ty, question=q, answer=str(a), split=sp))
        if len(out) == n: break
    return out
USED = set().union(*(Q(f"{H}/{p}") for p in ("probe.jsonl", "../data/sft_r1.jsonl", "../data/sft_r2.jsonl", "../data/sft_r3a.jsonl", "../data/sft_r3b.jsonl", "../data/pool_r4.jsonl")))
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    rows, r = [], random.Random(11); dev = [json.loads(l) for l in open(f"{KIT}/data/dev.jsonl", encoding="utf-8")]
    for f in harder.FAMILIES:
        v = [d for d in dev if d["family"] == f and d["question"] not in USED]; r.shuffle(v); rows += [{**{k: x[k] for k in ("family", "answer_type", "question", "answer")}, "split": "seen"} for x in v[:85]]
    with ProcessPoolExecutor(6) as ex:
        for o in ex.map(make, [("harder", f, 80) for f in harder.FAMILIES] + [("unseen", f, 57) for f in unseen.FAMILIES]): rows += o
    r.shuffle(rows)
    for i, x in enumerate(rows): x["id"] = f"f{i:05d}"
    with open(f"{H}/final.jsonl", "w", encoding="utf-8", newline="\n") as a, open(f"{H}/final_inputs.jsonl", "w", encoding="utf-8", newline="\n") as b:
        for x in rows: a.write(json.dumps(x, ensure_ascii=False) + "\n"); b.write(json.dumps({"id": x["id"], "question": x["question"]}, ensure_ascii=False) + "\n")
    print(len(rows), C.Counter(x["split"] for x in rows), "smallest group", min(C.Counter((x["split"], x["family"]) for x in rows).values()), "repeats", len(rows) - len({x["question"] for x in rows}))
