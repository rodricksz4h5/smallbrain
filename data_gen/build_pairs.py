"""Pairs for train_pairs.py from self_gen.py output.
python data_gen/build_pairs.py SELF_GLOB OUT [TEACHER_GLOB]
- right sometimes, wrong sometimes: up to 2 pairs (different attempts); a wrong finished answer is preferred over a cut-off one
- never right, but solved by the large teacher: the teacher's solution without a pair (plain learning)
- always right: a few rows without a pair, so that skills are kept"""
import collections as C, glob, json, random, sys
g, out = sys.argv[1:3]; tg = sys.argv[3] if len(sys.argv) > 3 else None; r = random.Random(4)
load = lambda g: [json.loads(l) for f in sorted(glob.glob(g)) for l in open(f, encoding="utf-8")]
ok = lambda t: t.count("ANSWER:") == 1 and t.strip().split("\n")[-1].startswith("ANSWER:")
last = lambda t: t.strip().split("\n")[-1].strip().lower()
X, T = load(g), {x["question"]: x for x in load(tg)} if tg else {}
pairs, plain, easy = [], C.defaultdict(list), C.defaultdict(list)
for x in X:
    good = [t.strip() for t, n in zip(x["texts"], x["n_tokens"]) if ok(t) and n <= 800]; row = lambda s, **k: dict(question=x["question"], solution=s, family=x["family"], **k)
    if x["correct"] == x["attempts"]:
        if good: easy[x["family"]].append(row(good[0], src="easy"))
    elif good:
        k = C.Counter(last(w["text"]) for w in x["wrong"] if w["finish"] == "stop")       # the wrong answer given most often comes first: it is the one that wins votes
        x["wrong"].sort(key=lambda w: (w["finish"] != "stop", -k[last(w["text"])]))
        for a, b in list(zip(good, x["wrong"]))[:2 if 2 <= x["correct"] <= 6 else 1]: pairs.append(row(a, src="pair", wrong=b["text"].rstrip(), wrong_cut=b["finish"] != "stop"))
    elif x["correct"] == 0 and x["question"] in T:
        t = [s.strip() for s, n in zip(T[x["question"]]["texts"], T[x["question"]]["n_tokens"]) if ok(s) and n <= 700]
        if t: plain[x["family"]].append(row(t[0], src="teacher"))
cut = [p for p in pairs if p["wrong_cut"]]; done = [p for p in pairs if not p["wrong_cut"]]; r.shuffle(cut); pairs = done + cut[:len(done) // 3]      # cut-off attempts at most a quarter
rows = pairs + [x for v in plain.values() for x in v] + [x for v in easy.values() for x in r.sample(v, min(20, len(v)))]; r.shuffle(rows)
P = [json.loads(l) for f in ("bench/probe.jsonl", "bench/final.jsonl") for l in open(f, encoding="utf-8")]
assert not {x["question"] for x in rows} & {p["question"] for p in P} and not {x["family"] for x in rows} & {p["family"] for p in P if p["split"] == "unseen"}
with open(out, "w", encoding="utf-8", newline="\n") as h:
    for x in rows: h.write(json.dumps(x, ensure_ascii=False) + "\n")
print("puzzles", len(X), "by correct attempts", dict(sorted(C.Counter(x["correct"] for x in X).items()))); print(out, len(rows), dict(C.Counter(x["src"] for x in rows)), "cut-off wrong", sum(x.get("wrong_cut", False) for x in rows)); print(C.Counter(x["family"] for x in rows).most_common(14))
