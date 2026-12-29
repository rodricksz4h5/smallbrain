"""Worked solutions for question styles that the model never learned (found from its practice answers, not from our tests):
letter codes, number codes, word sums, weekday of any date, clocks that gain or lose. Questions come from the public train.jsonl
(clock drift: own generator). A solution is kept only if its answer equals the official answer.   python data_gen/methods.py TRAIN OUT"""
import collections as C, datetime as dt, json, random, re, sys
A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"; P = lambda w: [A.index(c) + 1 for c in w]; W = lambda v: "".join(A[(x - 1) % 26] for x in v); J = lambda v: " ".join(map(str, v))
sg = lambda k: f"+{k}" if k >= 0 else str(k); near = lambda d: (d + 12) % 26 - 12; DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(); MON = "January February March April May June July August September October November December".split()
def running(v):
    o, t = [], v[0]
    for x in v[1:]: t += x; o.append(str(t))
    return "+".join(map(str, v)) + (" = " + ", ".join(o) if o else f" = {t}"), t
def letters(q):
    E = re.findall(r"\b([A-Z]{3,}) is written as ([A-Z]{3,})", q); m = re.search(r"code for ([A-Z]{3,})\?|How is ([A-Z]{3,}) written", q); d = re.search(r"decode ([A-Z]{3,})\b|Which word is written as ([A-Z]{3,})", q, re.I)
    if not E or not (m or d) or len(E[0][0]) != len(E[0][1]): return
    w, c = E[0]; T = {"Straight": lambda v: v, "Reversed": lambda v: v[::-1], "Opposite letters (27 - n)": lambda v: [27 - x for x in v], "Opposite and reversed": lambda v: [27 - x for x in v][::-1]}
    out = [f"{w} = {J(P(w))}. {c} = {J(P(c))}."]
    for name, f in T.items():
        v = f(P(w)); D = [near(b - a) for a, b in zip(v, P(c))]; const = len(set(D)) == 1; alt = len(D) > 3 and len(set(D[::2])) == 1 and len(set(D[1::2])) == 1
        G = [near(y - x) for x, y in zip(D, D[1:])]; grow = len(D) > 3 and len(set(G)) == 1 and not const and not alt
        if grow: D = [D[0] + i * G[0] for i in range(len(D))]
        out.append((f"{name}: " if name == "Straight" else f"{name}: {J(v)}. ") + f"Code minus letter: {', '.join(map(sg, D))}. " + ("Steady." if const else "Alternates." if alt else f"Changes by {sg(G[0])} each time." if grow else "Not steady."))
        if const or alt or grow: break
    else: return
    sh = lambda n: [D[0] + i * G[0] if grow else D[0] if const or i % 2 == 0 else D[1] for i in range(n)]; enc = lambda x: W([a + s for a, s in zip(f(P(x)), sh(len(x)))])
    if any(enc(a) != b for a, b in E): return
    rule = ({"Straight": "", "Reversed": "reverse, then ", "Opposite letters (27 - n)": "opposite letters, then ", "Opposite and reversed": "opposite letters, reverse, then "}[name]) + (sg(D[0]) if const else f"start at {sg(D[0])} and change by {sg(G[0])} each letter" if grow else f"{sg(D[0])} and {sg(D[1])} in turn"); out.append(f"Rule: {rule}.")
    for a, b in E[1:2]: out.append(f"Check {a}: {J(f(P(a)))} -> {J([(x + s - 1) % 26 + 1 for x, s in zip(f(P(a)), sh(len(a)))])} = {b}. Correct.")
    if d:
        x = d[1] or d[2]; v = P(x); u = [(a - s - 1) % 26 + 1 for a, s in zip(v, sh(len(v)))]; out.append(f"Undo it for {x} = {J(v)}. Take away the shift: {J(u)}."); y = u
        if "reverse" in name.lower(): y = y[::-1]; out.append(f"Reverse: {J(y)}.")
        if "Opposite" in name: y = [27 - a for a in y]; out.append(f"Opposite: {J(y)}.")
        return "\n".join(out), W(y)
    x = m[1] or m[2]; v = P(x); s = [f"Now {x} = {J(v)}."]
    if "Opposite" in name: v = [27 - a for a in v]; s.append(f"Opposite: {J(v)}.")
    if "reverse" in name.lower(): v = v[::-1]; s.append(f"Reversed: {J(v)}.")
    z = [a + b for a, b in zip(v, sh(len(v)))]; s.append(f"Add the shift: {J(z)}" + (f", with wrap-around {J([(a - 1) % 26 + 1 for a in z])}" if any(not 1 <= a <= 26 for a in z) else "") + ".")
    return "\n".join(out + [" ".join(s)]), W(z)
def nums(q):
    E = [(w, [int(x) for x in n.split("-")]) for w, n in re.findall(r"\b([A-Z]{3,}) is coded as ([\d-]*\d)", q)]; m = re.search(r"(?:How is |What is the code for )([A-Z]{3,})(?: coded)?\?", q); d = None
    if not E: return
    if not m:
        d = re.findall(r"(?:Decode|Which word is coded as) (\d[\d-]*\d)", q)
        if not d: return
    w, c = E[0]
    if len(w) != len(c): return
    out = [f"{w} = {J(P(w))}. Code: {J(c)}."]
    for rev in (0, 1):
        v = P(w)[::-1] if rev else P(w); i = 0; j = next((k for k in range(1, len(v)) if v[k] != v[0]), None)
        if j is None: return
        a, b = c[j] - c[0], v[j] - v[0]; head = (f"Code reversed order: letters {J(v)}. " if rev else "") + f"Two letters: {v[0]} -> {c[0]} and {v[j]} -> {c[j]}. "
        if a % b: out.append(head + f"Change in code {a}, change in letter {b}: not a whole multiple."); continue
        k = a // b; e = c[0] - k * v[0]; good = all(k * x + e == y for x, y in zip(v, c)) and k
        head += f"Change in code {a}, change in letter {b}, so multiply by {k}. {k} x {v[0]} = {k * v[0]}, so add {e}. "
        if good: out.append(head + "It fits every letter."); break
        x, y = next((x, y) for x, y in zip(v, c) if k * x + e != y) if k else (v[0], c[0]); out.append(head + (f"But {k} x {x} {'+' if e >= 0 else '-'} {abs(e)} = {k * x + e}, not {y}." if k else "Not possible."))
    else: return
    f = lambda x: [k * a + e for a in (P(x)[::-1] if rev else P(x))]
    if any(f(a) != b for a, b in E): return
    out.append(f"Rule: {'reverse the word, ' if rev else ''}{k} x letter {'+' if e >= 0 else '-'} {abs(e)}.")
    if m: x = m[1]; v = P(x)[::-1] if rev else P(x); out.append(f"Now {x}{' reversed' if rev else ''} = {J(v)}. " + ", ".join(f"{k * a}{sg(e)}={k * a + e}" if e else str(k * a) for a in v) + "."); return "\n".join(out), "-".join(map(str, f(x)))
    v = [int(x) for x in d[-1].split("-")]; u = [(x - e) // k for x in v]
    if any(not 1 <= x <= 26 for x in u): return
    out.append(f"Undo: {'subtract' if e >= 0 else 'add'} {abs(e)}: {J([x - e for x in v])}. Divide by {k}: {J(u)} = {W(u)}." + (f" Reverse: {W(u[::-1])}." if rev else "")); return "\n".join(out), W(u[::-1] if rev else u)
def wsum(q):
    E = [(w, int(n)) for w, n in re.findall(r"\b([A-Z]{3,}) = (\d+)", q)]; m = re.search(r"code for ([A-Z]{3,})|number is ([A-Z]{3,}) coded", q)
    if len(E) < 2 or not m: return
    S = [sum(P(w)) for w, _ in E]; L = [len(w) for w, _ in E]; K = [n for _, n in E]; out = ["Letter sums (A=1): " + "; ".join(f"{w} {running(P(w))[0]} ({len(w)} letters)" for w, _ in E) + "."]
    def fit(B):
        for k in (1, 2, 3):
            D = [c - k * b for c, b in zip(K, B)]
            if len(set(D)) == 1 and abs(D[0]) <= 12: return k, 0, D[0], D
            for a in (1, -1, 2, -2):
                e = {d - a * l for d, l in zip(D, L)}
                if len(e) == 1 and len(set(L)) > 1 and abs(next(iter(e))) <= 6: return k, a, next(iter(e)), D
    for name, B in (("sum", S), ("sum from the end", [27 * l - s for l, s in zip(L, S)])):
        if name != "sum": out.append("From the end (27 x letters - sum): " + "; ".join(f"27 x {l} - {s} = {b}" for l, s, b in zip(L, S, B)) + ".")
        r = fit(B)
        if r: break
        out.append(f"Code - {name}: {', '.join(str(c - b) for c, b in zip(K, B))}. No steady pattern, also not with 2 or 3 times the sum.")
    else: return
    k, a, e, D = r; kt = "" if k == 1 else f"{k} x "; out.append(f"Code - {kt}{name}: {', '.join(map(str, D))}. " + ("Always the same." if a == 0 else f"With {', '.join(map(str, L))} letters this is {a} x letters" + (f" {'+' if e >= 0 else '-'} {abs(e)}" if e else "") + "."))
    x = m[1] or m[2]; t, s = running(P(x)); o = f"Now {x}: {t}."; b = s
    if name != "sum": b = 27 * len(x) - s; o += f" 27 x {len(x)} - {s} = {b}."
    v = k * b
    if k > 1: o += f" {k} x {b} = {v}."
    ad = a * len(x) + e
    if ad: o += f" {v} {'+' if ad > 0 else '-'} {abs(ad)} = {v + ad}."
    return "\n".join(out + [o]), str(v + ad)
def weekday(q):
    m = re.search(r"(\d{1,2}) (" + "|".join(MON) + r") (\d{4})", q); lp = lambda y: y % 4 == 0 and (y % 100 or y % 400 == 0)
    if not m or len(re.findall(r"\d{4}", q)) != 1 or re.search(DAYS[0][:-3] + "|" + "|".join(DAYS), q.split("Answer")[0]): return
    d, mo, y = int(m[1]), MON.index(m[2]) + 1, int(m[3])
    if not 1900 <= y <= 2099: return
    n = abs(y - 2000); out = ["Start from 1 January 2000, a Saturday."]
    if y >= 2000: l = sum(1 for z in range(2000, y) if lp(z)); t = n + l; k = t % 7; out.append(f"From 2000 to {y}: {n} years and {l} leap days, {n} + {l} = {t}. {t} = 7 x {t // 7} + {k}, so 1 January {y} is {k} days later: {DAYS[(5 + k) % 7]}."); w = (5 + k) % 7
    else: l = sum(1 for z in range(y, 2000) if lp(z)); t = n + l; k = t % 7; out.append(f"From {y} to 2000: {n} years and {l} leap days, {n} + {l} = {t}. {t} = 7 x {t // 7} + {k}, so 1 January {y} is {k} days earlier: {DAYS[(5 - k) % 7]}."); w = (5 - k) % 7
    M = [31, 29 if lp(y) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][:mo - 1]; b = sum(M); f = b + d - 1
    out.append(f"{y} is {'a' if lp(y) else 'not a'} leap year. " + (f"Days before {MON[mo - 1]}: {running(M)[0]}. " if M else "") + f"Days after 1 January: {b} + {d} - 1 = {f}. {f} = 7 x {f // 7} + {f % 7}."); z = (w + f) % 7
    out.append(f"{f % 7} days after {DAYS[w]} is {DAYS[z]}."); assert z == dt.date(y, mo, d).weekday(); return "\n".join(out), DAYS[z]
def drift(r):
    g, u, h, el = r.randint(2, 12), r.choice(["gains", "loses"]), r.randint(4, 11), r.randint(12, 95); s = g * el; a = h * 60 + el * 60; T = a + (s if u == "gains" else -s); z = T % 1440; k = T // 1440
    sol = f"The clock {u} {g} x {el} = {s} minutes in total.\nStart {h:02d}:00 = {h * 60} minutes. {el} hours = {el * 60} minutes. {h * 60} + {el * 60} = {a}.\n{a} {'+' if u == 'gains' else '-'} {s} = {T}.\nWhole days: {T} - {k} x 1440 = {T} - {k * 1440} = {z}.\n{z} = {z // 60} x 60 + {z % 60}, so {z // 60:02d}:{z % 60:02d}."
    return f"A 24-hour clock {u} {g} minutes every hour. It is set right at {h:02d}:00. What time does it show after {el} true hours? Answer in 24-hour HH:MM format.", sol, f"{z // 60:02d}:{z % 60:02d}"
if __name__ == "__main__":
    tr, out = sys.argv[1:3]; r = random.Random(6); Q = {json.loads(l)["question"] for f in ("bench/probe.jsonl", "bench/final.jsonl") for l in open(f, encoding="utf-8")}; B, st = C.defaultdict(list), C.Counter()
    for l in open(tr, encoding="utf-8"):
        x = json.loads(l); q = x["question"]
        if q in Q or x["family"] not in ("coding", "calendar"): continue
        if x["family"] == "calendar": k, f = "weekday", weekday
        elif "coded phrase" in q: continue
        elif re.search(r"single number|one number to every word", q): k, f = "sum", wsum
        elif "hyphens" in q: k, f = "nums", nums
        else: k, f = "letters", letters
        z = f(q)
        if not z: st[k, "no solution"] += k != "weekday"; continue
        good = z[1].lower() == str(x["answer"]).lower(); st[k, "right" if good else "wrong"] += 1
        if good: B[k, x["difficulty"]].append(dict(question=q, solution=f"{z[0]}\nANSWER: {x['answer']}", family=x["family"], src="method"))
    print(dict(sorted(st.items()))); rows = []
    for (k, d), n in {("letters", 1): 40, ("letters", 2): 160, ("letters", 3): 330, ("nums", 1): 40, ("nums", 2): 140, ("nums", 3): 240, ("sum", 1): 60, ("sum", 2): 160, ("sum", 3): 280, ("weekday", 3): 330}.items(): v = B[k, d]; r.shuffle(v); rows += v[:n]; print(k, d, len(v), "->", min(n, len(v)))
    seen = set()
    while len(seen) < 200:
        q, s, a = drift(r)
        if q not in Q and q not in seen: seen.add(q); rows.append(dict(question=q, solution=f"{s}\nANSWER: {a}", family="calendar", src="method"))
    sys.path.insert(0, "data_gen"); import hard; n = 0; h = random.Random("methods-hard")
    while n < 330:                                             # above level 3: the shift grows along the word, also reversed or opposite
        q, a, t, _ = hard.coding(h); z = letters(q)
        if q in Q or q in seen or not z: continue
        assert z[1] == a, (q, a, z); seen.add(q); n += 1; rows.append(dict(question=q, solution=f"{z[0]}\nANSWER: {a}", family="coding", src="method"))
    r.shuffle(rows); open(out, "w", encoding="utf-8", newline="\n").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows); print(len(rows), "rows; longest", max(len(x["solution"]) for x in rows))
