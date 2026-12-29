"""Round 4 training files from the model's own correct solutions (self_gen.py).
Puzzles the model gets right only sometimes teach the most, so they get two solutions; puzzles it always solves are capped.
python data_gen/build_r4.py SELF_GLOB BASE_SFT OUT_FULL OUT_SHORT
OUT_FULL = BASE_SFT + self data (train from the original base); OUT_SHORT = self data + 6,000 rows of BASE_SFT (continue from the best model)"""
import collections as C, glob, json, random, sys
g, base, full, short = sys.argv[1:5]; r = random.Random(4); X = [json.loads(l) for f in sorted(glob.glob(g)) for l in open(f, encoding="utf-8")]
ok = lambda t: t.count("ANSWER:") == 1 and t.strip().split("\n")[-1].startswith("ANSWER:")
S, easy = [], C.defaultdict(list); H = C.Counter(x["correct"] for x in X)
for x in X:
    T = [t.strip() for t, n in zip(x["texts"], x["n_tokens"]) if ok(t) and n <= 800]; T = list(dict.fromkeys(T))
    mk = lambda t: dict(question=x["question"], solution=t, family=x["family"], src="self")
    if not T: continue
    if x["correct"] >= x["attempts"]: easy[x["family"]].append(mk(T[0]))
    else: S += [mk(t) for t in T[:2 if x["correct"] <= 5 else 1]]
for v in easy.values(): r.shuffle(v); S += v[:60]
B = [json.loads(l) for l in open(base, encoding="utf-8")]; P = [json.loads(l) for l in open("bench/probe.jsonl", encoding="utf-8")]
assert not {x["question"] for x in S} & {p["question"] for p in P} and not {x["family"] for x in S} & {p["family"] for p in P if p["split"] == "unseen"}
for o, rows in ((full, B + S), (short, S + r.sample(B, min(6000, len(B))))):
    rows = rows[:]; r.shuffle(rows)
    with open(o, "w", encoding="utf-8", newline="\n") as h:
        for x in rows: h.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(o, len(rows), dict(C.Counter(x["src"] for x in rows)))
print("puzzles by correct attempts", dict(sorted(H.items()))); print("self rows by type", C.Counter(x["family"] for x in S).most_common(12))
