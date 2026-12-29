"""Round 6: worked methods for the styles the model never learned + pairs for the types it solves only sometimes, so other skills are kept.
python data_gen/build_r6.py METHODS PAIRS OUT"""
import collections as C, json, random, sys
m, p, out = sys.argv[1:4]; r = random.Random(6); L = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
M, X = L(m), L(p); G = C.defaultdict(list); taught = {x["question"] for x in M}
for x in X:
    if x["src"] == "pair" and x["question"] not in taught and x["family"] != "coding": G[x["family"]].append(x)       # old coding attempts guess at rules, so they are left out
want = dict(scheduling=380, seating=330, blood=260, calendar=120, series=140, arith=120, direction=60); rows = M[:]
for f, v in G.items(): r.shuffle(v); rows += v[:want.get(f, 8)]
E = C.defaultdict(list); [E[x["family"]].append(x) for x in X if x["src"] == "easy"]; rows += [x for v in E.values() for x in r.sample(v, min(7, len(v)))]
r.shuffle(rows); P = [json.loads(l) for f in ("bench/probe.jsonl", "bench/final.jsonl") for l in open(f, encoding="utf-8")]
assert not {x["question"] for x in rows} & {x["question"] for x in P} and not {x["family"] for x in rows} & {x["family"] for x in P if x["split"] == "unseen"}
assert all(x["solution"].count("ANSWER:") == 1 for x in rows)
open(out, "w", encoding="utf-8", newline="\n").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
print(out, len(rows), dict(C.Counter(x["src"] for x in rows)), C.Counter(x["family"] for x in rows).most_common(10), "steps", len(rows) // 16)
