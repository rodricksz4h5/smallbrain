"""Round 7: step-by-step lessons for styles the model rarely solves + the large teacher's solutions of never-solved puzzles + pairs that keep the other skills.
python data_gen/build_r7.py CODING CALENDAR TEACHER PAIRS OUT"""
import collections as C, json, random, sys
c, k, t, p, out = sys.argv[1:6]; r = random.Random(7); L = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]; rows = []
ok = lambda s: s.count("ANSWER:") == 1 and s.strip().split("\n")[-1].startswith("ANSWER:")
def kind(x):
    q = x["question"]; f = x["family"]; dec = any(w in q for w in ("ecode", "Which word"))
    if f == "calendar": return "drift" if "24-hour clock" in q else "scratch" if "Start from a known" in x["solution"] else "ref"
    return "sum" if "Sum " in x["solution"] else ("nums" if "hyphens" in q or "is coded as" in q else "letters") + ("-decode" if dec else "")
G = C.defaultdict(list); [G[kind(x)].append(x) for x in L(c) + L(k)]
for n, m in {"letters": 260, "letters-decode": 110, "nums": 90, "nums-decode": 60, "sum": 110, "drift": 110, "ref": 200, "scratch": 80}.items(): r.shuffle(G[n]); G[n].sort(key=lambda x: "wrap-around" not in x["question"] and n == "letters"); rows += r.sample(G[n], m)
taught = {x["question"] for x in rows}; T = C.defaultdict(list)
for x in L(t):
    g = sorted((n, s.strip()) for s, n in zip(x["texts"], x["n_tokens"]) if ok(s) and n <= 650)
    if g and x["family"] not in ("coding", "scheduling") and x["question"] not in taught and "24-hour clock" not in x["question"]: T[x["family"]].append(dict(question=x["question"], solution=g[0][1], family=x["family"], src="teacher"))
for f, v in T.items(): r.shuffle(v); rows += v[:110]
taught = {x["question"] for x in rows}; X = [x for x in L(p) if x["src"] in ("pair", "easy") and x["question"] not in taught]; H = C.defaultdict(list)
for x in X:
    if x["src"] == "pair": H[x["family"]].append(x)
rows += [x for v in H.values() for x in v] + [x for x in X if x["src"] == "easy"]
r.shuffle(rows); P = [json.loads(l) for f in ("bench/probe.jsonl", "bench/final.jsonl") for l in open(f, encoding="utf-8")]
assert not {x["question"] for x in rows} & {x["question"] for x in P} and not {x["family"] for x in rows} & {x["family"] for x in P if x["split"] == "unseen"}; assert all(ok(x["solution"]) for x in rows)
open(out, "w", encoding="utf-8", newline="\n").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows); print(out, len(rows), dict(C.Counter(x["src"] for x in rows)), C.Counter((x["src"], x["family"]) for x in rows).most_common(16), "steps", len(rows) // 16)
