"""Puzzle pool for round 4 (the model practises on these and is trained on its own correct solutions). No probe question, no unseen probe type.
python data_gen/pool_r4.py TRAIN_JSONL OUT PART   (PART: public | own | one family name of hard.py / hard2.py)"""
import json, os, random, sys, collections as C
ROUND = int(os.environ.get("ROUND", 4)); SIZE = {4: (700, 90, 250, 400), 5: (560, 45, 160, 260), 6: (260, 25, 450, 700), 7: (190, 12, 300, 330), 9: (150, 38, 300, 300)}[ROUND]      # public, own, scheduling, other hard
sys.path.insert(0, "data_gen")
HINT={"name":"Answer with just the name.","integer":"Answer with just the integer.","decimal":"Answer with just the number, rounded to 2 decimal places if needed.","word":"Answer with just the word.","sequence":"Answer with just the term, no spaces.","time":"Answer in 24-hour HH:MM format."}   # same endings as teacher_r3.py
tr, out, part = sys.argv[1:4]; rows = []
used = {json.loads(l)["question"] for f in ("bench/probe.jsonl", "data/sft_r2.jsonl", "data/sft_r3a.jsonl", "data/sft_r3b.jsonl", *(["data/pool_r4.jsonl", "bench/final.jsonl"] if ROUND > 4 else []), *(["data/pool_r5.jsonl"] if ROUND > 5 else []), *(["data/pairs_r7.jsonl"] if ROUND > 6 else []), *(["data/pool_r7.jsonl"] if ROUND > 7 else [])) for l in open(f, encoding="utf-8")}
r = random.Random(f"r{ROUND}-{part}")
def add(f, q, a, t, src):
    if q not in used: used.add(q); rows.append(dict(family=f, question=q, answer=str(a), answer_type=t, src=src)); return True
if part == "public":
    G = C.defaultdict(list)
    for l in open(tr, encoding="utf-8"):
        x = json.loads(l)
        if x["difficulty"] >= 2: G[x["family"]].append(x)
    for f, v in G.items():
        r.shuffle(v); n = 0
        for x in v:
            n += bool(add(f, x["question"], x["answer"], x["answer_type"], "public"))
            if n == SIZE[0]: break
elif part == "own":
    import families, families2
    for F in (families.FAMILIES, families2.FAMILIES):
        for f, g in F.items():
            n = 0
            for _ in range(1500):
                q, a, t = g(r); n += bool(add(f, q + " " + HINT[t], a, t, "own"))
                if n == SIZE[1]: break
else:
    import hard, hard2
    g = hard.FAMILIES.get(part) or getattr(hard2, part); n = 0
    for _ in range(3000):
        q, a, t, s = g(r); n += bool(add(part, q, a, t, "hard"))
        if n == SIZE[2 if part == "scheduling" else 3]: break
with open(out, "w", encoding="utf-8", newline="\n") as h:
    for x in rows: h.write(json.dumps(x, ensure_ascii=False) + "\n")
print(part, len(rows), flush=True)
