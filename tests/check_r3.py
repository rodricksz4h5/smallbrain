"""Checks on the round 3 training files before they are sent: no probe question, no unseen probe type, no repeats, one ANSWER line, correct answers.
python tests/check_r3.py TEACHER_GLOB[,GLOB] FILE..."""
import collections as C, glob, json, sys
sys.path.insert(0, glob.glob("starter_kit/*/")[0])
from evaluate import extract_answer as X, normalize_answer as N
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
P = load("bench/probe.jsonl")
PQ, UN = {p["question"] for p in P}, {p["family"] for p in P if p["split"] == "unseen"}
key = {}
for g in sys.argv[1].split(","):
    for f in glob.glob(g):
        for x in load(f): key[x["question"]] = (x["answer"], x["answer_type"])
for f in [glob.glob("starter_kit/*/data/train.jsonl")[0], "data_gen/hard.jsonl", "data_gen/hard2.jsonl"]:
    for x in load(f): key.setdefault(x["question"], (x["answer"], x["answer_type"]))
for p in sys.argv[2:]:
    R = load(p); Q = [x["question"] for x in R]; bad = C.Counter()
    for x in R:
        s = x["solution"].strip()
        bad["not exactly one ANSWER line"] += s.count("ANSWER:") != 1 or not s.split("\n")[-1].startswith("ANSWER:")
        if x["question"] not in key: bad["answer unknown"] += 1; continue
        a, t = key[x["question"]]
        bad["wrong answer"] += N(X(s), t) != N(str(a), t)
    print(p, len(R), dict(C.Counter(x["src"] for x in R)), "types", len({x["family"] for x in R}))
    print("  in probe", len(set(Q) & PQ), "| unseen types", {x["family"] for x in R} & UN, "| repeats", len(Q) - len(set(Q)), "| problems", {k: v for k, v in bad.items() if v})
    assert not set(Q) & PQ and not {x["family"] for x in R} & UN and len(Q) == len(set(Q)) and not any(bad.values()), "FAILED"
print("ROUND 3 FILES OK")
