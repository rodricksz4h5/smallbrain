"""Ability or reliability? For each training round, from 10 attempts per probe puzzle (greedy + 9 sampled):
ever = right at least once, single = mean accuracy of one attempt, vote = majority, cut = attempts without an answer, top wrong = share of puzzles where one wrong answer beats the right one."""
import collections as C, json, sys, statistics as st
R = sys.argv[1:]; sys.argv = ["x"]; sys.path.insert(0, "starter_kit/small_brain_big_reasoning_starter_kit"); exec(open("tools/votes.py", encoding="utf-8").read().split("for d in D:")[0])
def fam(v):
    m = C.defaultdict(lambda: C.defaultdict(list)); [m[P[i]["split"]][P[i]["family"]].append(x) for i, x in v.items()]; return {s: st.mean(st.mean(a) for a in f.values()) for s, f in m.items()}
for d in R:
    G = C.defaultdict(list)
    for l in open(d + "/generations.jsonl", encoding="utf-8"):
        g = json.loads(l)
        if g["sample"] < 10: a = an(g["text"]); G[g["id"]].append((vk(a) if a else "", bool(a) and bool(ok(a, P[g["id"]])), g["n_tokens"]))
    ever, one, vote, cut, lost = {}, {}, {}, {}, {}
    for i, v in G.items():
        c = C.Counter(a for a, _, _ in v if a); top = c.most_common(1)[0][0] if c else None; good = {a for a, r, _ in v if r}
        ever[i] = bool(good); one[i] = sum(r for _, r, _ in v) / len(v); vote[i] = top in good; cut[i] = sum(not a for a, _, _ in v) / len(v); lost[i] = bool(good) and top not in good
    ob = lambda v: (lambda q: q["seen"] ** .3 * q["harder"] ** .3 * q["unseen"] ** .4)(fam(v)); m = lambda v: st.mean(fam(v).values())
    print(d.split("/")[-1].ljust(6), "attempts", len(next(iter(G.values()))), "| S ever %.3f single %.3f vote %.3f" % (ob(ever), ob(one), ob(vote)), "| of solvable puzzles won by vote %.3f" % (sum(vote[i] for i in vote if ever[i]) / sum(ever.values())), "| no answer %.3f outvoted %.3f" % (m(cut), m(lost)), "| tokens", round(st.mean(t for v in G.values() for _, _, t in v)))
