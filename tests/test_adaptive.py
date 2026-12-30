"""The real worker of submission/solve.py replayed on saved attempts, with a simulated clock (time = generated tokens).
Checks: every puzzle gets 2 attempts, no (puzzle, sample) twice, the time limit holds, and the score against equal rounds. test_adaptive.py RUN_DIR"""
import collections as C, importlib.util, json, os, random, sys, tempfile, types
D = sys.argv[1]; sys.path.insert(0, "starter_kit/small_brain_big_reasoning_starter_kit")
A = C.defaultdict(list)
for l in open(D + "/generations.jsonl", encoding="utf-8"): g = json.loads(l); A[g["id"]].append(g)
rows = [json.loads(l) for l in open("bench/probe.jsonl", encoding="utf-8")]; P = {r["id"]: r for r in rows}
import evaluate as E
def run(mod, limit, speed, seed, start=300):
    sp = importlib.util.spec_from_file_location("s", mod); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S); now = [float(start)]; r = random.Random(seed); pos = C.Counter(); perm = {i: [A[i][0]] + r.sample(A[i][1:], len(A[i]) - 1) for i in A}; per_tok = speed / sum(sum(g["n_tokens"] for g in A[i]) / len(A[i]) for i in A)
    class SP:
        def __init__(s, **k): s.k = k
    class LLM:
        def __init__(s, *a, **k): pass
        def generate(s, prompts, sps, use_tqdm=False):
            out = []; tot = 0; assert len(prompts) == len(sps)
            for p in prompts: g = perm[p][min(pos[p], len(perm[p]) - 1)]; pos[p] += 1; tot += g["n_tokens"]; out.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=g["text"], token_ids=[0] * g["n_tokens"])]))
            now[0] += tot * per_tok + 12; return out                       # 12 s: the last long attempts of a round run alone
    sys.modules["vllm"] = types.SimpleNamespace(LLM=LLM, SamplingParams=SP); S.time = types.SimpleNamespace(time=lambda: now[0], sleep=lambda x: None); S.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_bf16_supported=lambda **k: True)); S.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a: None)
    S.prompt = lambda tok, q: q; S.ADAPTER = None; S.VOTE_LIMIT_S = limit; f = tempfile.mktemp(); so = sys.stdout; sys.stdout = open(os.devnull, "w")
    try: S.vllm_worker([dict(id=r["id"], question=r["id"]) for r in rows], f, 0.0)
    finally: sys.stdout = so
    R, ready = S.read_rounds(f); n = sum(map(len, R.values())); assert ready and all(len(R[v]) == len(rows) for v in (0, 1)) and n == sum(pos.values()), (n, sum(pos.values())); assert sorted(R) == list(range(len(R)))
    ans = {i: S.majority([S.extract_answer(R[v][i]["text"]) for v in R if i in R[v]]) for i in P}; m = C.defaultdict(list)
    for i, x in P.items(): m[x["split"], x["family"]].append(judge(ans[i], x))
    q = C.defaultdict(list); [q[k[0]].append(sum(v) / len(v)) for k, v in m.items()]; q = {k: sum(v) / len(v) for k, v in q.items()}
    return q["seen"] ** .3 * q["harder"] ** .3 * q["unseen"] ** .4, now[0], len(R), n / len(rows), max(pos.values())
sys_argv = sys.argv; sys.argv = ["x"]; src = open("tools/votes.py", encoding="utf-8").read().split("for d in D:")[0]; ns = {}; exec(src, ns); judge = lambda a, x: bool(a) and ns["ok"](a, x)
for limit, speed, name in ((3300, 480, "about T4 / L4 with 2,000 puzzles"), (5400, 430, "L4 expected"), (5400, 800, "T4")):
    for mod in ("submission/older/solve_equal_rounds.py", "submission/solve.py"):
        z = [run(mod, limit, speed, k) for k in range(4)]; assert all(x[1] <= limit for x in z), z
        print(name.ljust(34), ("equal" if "older" in mod else "ADAPTIVE").ljust(9), "S %.4f" % (sum(x[0] for x in z) / 4), "ends at %d of %d s" % (max(x[1] for x in z), limit), "attempts per puzzle %.1f" % (sum(x[3] for x in z) / 4), "most", max(x[4] for x in z), flush=True)
print("ALL OK")
