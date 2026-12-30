"""Round 7: coding lessons with every small step written out ("O=15", "15-18=-3"). Round 6 listed only results and made the model worse.
Styles: letter codes (also decoding), number codes, word sums. Questions: public train.jsonl and hard.py. Kept only if the answer is the official one.
python data_gen/methods7.py TRAIN OUT"""
import collections as C, json, random, re, sys
A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"; N = lambda c: A.index(c) + 1; L = lambda n: A[(n - 1) % 26]; S = lambda w: " ".join(f"{c}={N(c)}" for c in w); near = lambda d: (d + 12) % 26 - 12; sg = lambda k: f"+{k}" if k >= 0 else str(k)
def move(c, s):                                             # one letter, one shift, wrap-around written out
    n = N(c); m = n + s; z = (m - 1) % 26 + 1; return f"{n}{'+' if s >= 0 else '-'}{abs(s)}={m}" + (f"->{z}" if z != m else "") + f"={L(z)}"
def diff(a, b):                                             # code letter a minus word letter b
    d = N(a) - N(b); e = near(d); return f"{N(a)}-{N(b)}={d}" + (f"->{sg(e)}" if e != d else "")
def pattern(D):
    G = [near(y - x) for x, y in zip(D, D[1:])]
    if len(set(D)) == 1: return "same", lambda i: D[0], f"Always {sg(D[0])}."
    if len(D) > 2 and len(set(G)) == 1: return "grow", lambda i: near(D[0] + i * G[0]), f"They start at {sg(D[0])} and change by {sg(G[0])} each time."
    if len(D) > 3 and len(set(D[::2])) == 1 and len(set(D[1::2])) == 1: return "alt", lambda i: D[i % 2], f"They take turns: {sg(D[0])}, {sg(D[1])}."
def letters(q):
    E = re.findall(r"\b([A-Z]{3,}) is written as ([A-Z]{3,})", q); m = re.search(r"code for ([A-Z]{3,})\?|How is ([A-Z]{3,}) written", q); d = re.search(r"decode ([A-Z]{3,})\b|Which word is written as ([A-Z]{3,})", q, re.I)
    if not E or not (m or d) or any(len(a) != len(b) for a, b in E): return
    w, c = E[0]; out = [f"{w}: {S(w)}.", f"Code {c}: {S(c)}."]
    flip = lambda x: "".join(L(27 - N(k)) for k in x); T = [("", lambda x: x), ("Reversed", lambda x: x[::-1]), ("Opposite", flip), ("Opposite, then reversed", lambda x: flip(x)[::-1])]
    for name, f in T:
        v = f(w); D = [near(N(b) - N(a)) for a, b in zip(v, c)]; p = pattern(D); k = len(D)
        if not p: k = next((k for k in range(3, len(D) + 1) if not pattern(D[:k]) and len(set(D[:k:2])) > 1), len(D))
        head = "Same order" if not name else f"{name}: {S(v)}" if name == "Reversed" else (f"Opposite letters: " + ", ".join(f"27-{N(x)}={27 - N(x)}" for x in w) + (f". Reversed: {S(v)}" if "rev" in name else ""))
        out.append(f"{head}. Code minus letter: {', '.join(diff(b, a) for a, b in zip(v[:k], c[:k]))}. " + (p[2] if p else "No pattern."))
        if p: break
    else: return
    sh = p[1]; enc = lambda x: "".join(L(N(a) + sh(i)) for i, a in enumerate(f(x)))
    if any(enc(a) != b for a, b in E): return
    out.append("Rule: " + {"": "keep the order", "Reversed": "reverse the word", "Opposite": "take opposite letters", "Opposite, then reversed": "take opposite letters, then reverse"}[name] + ", then add the shifts.")
    if len(E) > 1: a, b = E[1]; out.append(f"Check {a}: {f(a)[:3]} gives {', '.join(move(k, sh(i)) for i, k in enumerate(f(a)[:3]))}. {b} starts with {b[:3]}, correct.")
    if m:
        x = m[1] or m[2]; out.append(f"Now {x}: {S(x)}."); v = f(x)
        if "Opp" in name: out.append("Opposite: " + ", ".join(f"27-{N(k)}={27 - N(k)}={L(27 - N(k))}" for k in x) + ".")
        if "ev" in name: out.append(f"Reversed: {S(v)}.")
        z = enc(x); out.append("Add the shifts: " + ", ".join(move(k, sh(i)) for i, k in enumerate(v)) + "."); out.append(f"Code: {z}."); return "\n".join(out), z
    x = d[1] or d[2]; u = "".join(L(N(a) - sh(i)) for i, a in enumerate(x)); out.append(f"Go backwards from {x}: {S(x)}."); out.append("Take away the shifts: " + ", ".join(move(k, -sh(i)) for i, k in enumerate(x)) + f". This gives {u}.")
    if "ev" in name: u = u[::-1]; out.append(f"Reverse it: {u}.")
    if "Opp" in name: y = flip(u); out.append("Opposite: " + ", ".join(f"27-{N(k)}={27 - N(k)}={L(27 - N(k))}" for k in u) + "."); u = y
    out.append(f"Word: {u}."); return "\n".join(out), u
def nums(q):
    E = [(w, [int(x) for x in n.split("-")]) for w, n in re.findall(r"\b([A-Z]{3,}) is coded as ([\d-]*\d)", q)]; m = re.search(r"(?:How is |What is the code for )([A-Z]{3,})(?: coded)?\?", q); d = re.findall(r"(?:Decode|Which word is coded as) (\d[\d-]*\d)", q)
    if not E or not (m or d): return
    w, c = E[0]
    if len(w) != len(c) or len(set(w)) < 2: return
    out = [f"{w}: {S(w)}.", f"Code: {', '.join(map(str, c))}."]
    for rev in (0, 1):
        v = w[::-1] if rev else w; j = next((k for k in range(1, len(v)) if v[k] != v[0]), None); a, b = c[j] - c[0], N(v[j]) - N(v[0])
        out.append(("Reversed: " + S(v) + ". " if rev else "") + f"Compare {v[0]}={N(v[0])} with {v[j]}={N(v[j])}: the letter changes by {N(v[j])}-{N(v[0])}={b}, the code by {c[j]}-{c[0]}={a}.")
        if a % b or not a: out.append(f"{a} is not a whole multiple of {b}, so this order is wrong." if a else "The code does not change, so this order is wrong."); continue
        k = a // b; e = c[0] - k * N(v[0]); bad = next((i for i, x in enumerate(v) if k * N(x) + e != c[i]), None); f = lambda x: f"{k}x{N(x)}={k * N(x)}, {k * N(x)}{sg(e)}={k * N(x) + e}"
        out.append(f"{a}/{b}={k}, so multiply by {k}. {k}x{N(v[0])}={k * N(v[0])}, and {c[0]}-{k * N(v[0])}={e}, so add {e}." if k * N(v[0]) >= 0 else f"{a}/{b}={k}, so multiply by {k}. {k}x{N(v[0])}={k * N(v[0])}, and {c[0]}+{-k * N(v[0])}={e}, so add {e}.")
        if bad is None: i = len(v) - 1; out.append(f"Test {v[i]}: {f(v[i])}. Correct."); break
        out.append(f"Test {v[bad]}: {f(v[bad])}, but the code is {c[bad]}. This order is wrong.")
    else: return
    g = lambda x: [k * N(y) + e for y in (x[::-1] if rev else x)]
    if any(g(a) != b for a, b in E): return
    out.append(f"Rule: {'reverse the word, ' if rev else ''}multiply by {k}, add {e}.")
    if m: x = m[1]; v = x[::-1] if rev else x; out += [f"Now {x}{' reversed' if rev else ''}: {S(v)}.", "; ".join(f"{y}: {f(y)}" for y in v) + "."]; return "\n".join(out), "-".join(map(str, g(x)))
    v = [int(x) for x in d[-1].split("-")]
    if any((x - e) % k or not 1 <= (x - e) // k <= 26 for x in v): return
    u = "".join(L((x - e) // k) for x in v); out.append("Go backwards: " + "; ".join(f"{x}{'-' if e >= 0 else '+'}{abs(e)}={x - e}, {x - e}/{k}={(x - e) // k}={L((x - e) // k)}" for x in v) + f". This gives {u}.")
    if rev: u = u[::-1]; out.append(f"Reverse it: {u}.")
    return "\n".join(out), u
def add(v):
    t, o = v[0], []
    for x in v[1:]: o.append(f"{t}+{x}={t + x}"); t += x
    return ", ".join(o), t
def wsum(q):
    E = [(w, int(n)) for w, n in re.findall(r"\b([A-Z]{3,}) = (\d+)", q)]; m = re.search(r"code for ([A-Z]{3,})|number is ([A-Z]{3,}) coded", q)
    if len(E) < 2 or not m: return
    out = []; s = []; K = [n for _, n in E]; n = [len(w) for w, _ in E]
    for w, _ in E: a, t = add([N(c) for c in w]); s.append(t); out.append(f"{w}: {S(w)}. {a}. Sum {t}, {len(w)} letters.")
    for name, B in (("sum", s), ("sum from the end", [27 * l - x for l, x in zip(n, s)])):
        if name != "sum": out.append("Count from the end (Z=1): " + "; ".join(f"27x{l}={27 * l}, {27 * l}-{x}={b}" for l, x, b in zip(n, s, B)) + ".")
        hit = None
        for k in (1, 2, 3):
            D = [c - k * b for c, b in zip(K, B)]; out.append(f"Code minus {'' if k == 1 else f'{k} times '}the {name}: " + ", ".join(f"{c}-{k * b}={x}" for c, b, x in zip(K, B, D)) + ".")
            if len(set(D)) == 1 and abs(D[0]) <= 12: hit = (k, 0, D[0]); out[-1] += " Always the same."; break
            for a in (1, -1, 2, -2):
                e = {x - a * l for x, l in zip(D, n)}
                if len(e) == 1 and len(set(n)) > 1 and abs(next(iter(e))) <= 6: hit = (k, a, next(iter(e))); break
            if hit: out[-1] += f" With {', '.join(map(str, n))} letters, this is {a} x the number of letters" + (f" {'+' if hit[2] > 0 else '-'} {abs(hit[2])}" if hit[2] else "") + "."; break
            out[-1] += " No pattern."
        if hit: break
    else: return
    k, a, e = hit; x = m[1] or m[2]; t, z = add([N(c) for c in x]); out.append(f"Now {x}: {S(x)}. {t}. Sum {z}, {len(x)} letters.")
    if name != "sum": out.append(f"From the end: 27x{len(x)}={27 * len(x)}, {27 * len(x)}-{z}={27 * len(x) - z}."); z = 27 * len(x) - z
    if k > 1: out.append(f"{k}x{z}={k * z}."); z *= k
    j = a * len(x) + e
    if j: out.append(f"{z}{sg(j)}={z + j}.")
    return "\n".join(out), str(z + j)
if __name__ == "__main__":
    tr, o = sys.argv[1:3]; r = random.Random(7); T = {json.loads(l)["question"] for f in ("bench/probe.jsonl", "bench/final.jsonl") for l in open(f, encoding="utf-8")}; B, st = C.defaultdict(list), C.Counter()
    for l in open(tr, encoding="utf-8"):
        x = json.loads(l); q = x["question"]
        if q in T or x["family"] != "coding" or "coded phrase" in q: continue
        k, f = ("sum", wsum) if re.search(r"single number|one number to every word", q) else ("nums", nums) if "hyphens" in q else ("letters", letters); z = f(q)
        if not z: st[k, "no solution"] += 1; continue
        good = z[1].lower() == str(x["answer"]).lower(); st[k, "right" if good else "WRONG"] += 1
        if good: B[k + ("-decode" if re.search("decode|Which word", q, re.I) else ""), x["difficulty"]].append(dict(question=q, solution=f"{z[0]}\nANSWER: {x['answer']}", family="coding", src="method7"))
    print(dict(st)); sys.path.insert(0, "data_gen"); import hard; h = random.Random("methods7-hard"); seen = set(); bad = 0
    while len(seen) < 700:
        q, a, *_ = hard.coding(h); z = letters(q)
        if q in T or q in seen: continue
        if not z: bad += 1; continue
        assert z[1] == a, (q, a, z); seen.add(q); B["letters", 4].append(dict(question=q, solution=f"{z[0]}\nANSWER: {a}", family="coding", src="method7"))
    rows = [x for v in B.values() for x in v]; print({k: len(v) for k, v in sorted(B.items())}, "hard without solution", bad, "WRONG", sum(v for k, v in st.items() if k[1] == "WRONG"))
    open(o, "w", encoding="utf-8", newline="\n").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows); print(len(rows))
