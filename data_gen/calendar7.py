"""Round 7: calendar and clock lessons with every small step written out. No negative remainders and no "mod".
python data_gen/calendar7.py TRAIN OUT"""
import collections as C, datetime as dt, json, random, re, sys
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(); MON = "January February March April May June July August September October November December".split(); MR = "|".join(MON); DR = "|".join(DAYS)
lp = lambda y: y % 4 == 0 and (y % 100 != 0 or y % 400 == 0); ln = lambda y, m: [31, 29 if lp(y) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]; D = lambda d: f"{d.day} {MON[d.month - 1]} {d.year}"
def run(v):
    t, o = v[0], []
    for x in v[1:]: o.append(f"{t}+{x}={t + x}"); t += x
    return (", ".join(o) if o else str(t)), t
def seven(t): return f"{t} is less than 7." if t < 7 else f"7x{t // 7}={t // 7 * 7}, {t}-{t // 7 * 7}={t % 7}."
def count(day, k, back=False):
    i = DAYS.index(day); s = [DAYS[(i + (-j if back else j)) % 7] for j in range(1, k + 1)]
    return (f"Count {k} {'back' if back else 'forward'} from {day}: " + ", ".join(f"{x} ({j})" for j, x in enumerate(s, 1)) + ".", s[-1]) if k else (f"0 left over, so it is the same day: {day}.", day)
def ref(a, day, b):                                         # a is a known weekday, b is wanted
    if a == b or (a.month, a.day) == (2, 29) or (b.month, b.day) == (2, 29): return
    lo, hi = min(a, b), max(a, b); n = hi.year - lo.year; n -= dt.date(lo.year + n, lo.month, lo.day) > hi; mid = dt.date(lo.year + n, lo.month, lo.day); F = [y for y in range(lo.year, mid.year + 1) if lp(y) and lo < dt.date(y, 2, 29) <= mid]; out = []; t = 0
    if n: t = n + len(F); out.append(f"Whole years: {D(lo)} to {D(mid)} is {n} year{'s' * (n > 1)}, so {n} day{'s' * (n > 1)}. 29 February is passed in: {', '.join(map(str, F)) if F else 'no year'}. That is {len(F)} more. {n}+{len(F)}={t}.")
    if mid != hi:
        if (mid.year, mid.month) == (hi.year, hi.month): r = hi.day - mid.day; out.append(f"Then {D(mid)} to {D(hi)}: {hi.day}-{mid.day}={r} days.")
        else:
            y, m = mid.year, mid.month; P = [(MON[m - 1], ln(y, m) - mid.day, f"{ln(y, m)}-{mid.day}={ln(y, m) - mid.day}")]; m += 1
            if m > 12: y, m = y + 1, 1
            while (y, m) != (hi.year, hi.month):
                P.append((MON[m - 1], ln(y, m), str(ln(y, m)))); m += 1
                if m > 12: y, m = y + 1, 1
            P.append((MON[m - 1], hi.day, str(hi.day))); s, r = run([p[1] for p in P]); out.append(f"Then {D(mid)} to {D(hi)}: " + ", ".join(f"{p[0]} {p[2]}" for p in P) + f". {s}.")
        if n: out.append(f"All days: {t}+{r}={t + r}.")
        t += r
    if not n and out: out[0] = "Less than a year apart. " + out[0][5:]
    out.append("Take out whole weeks: " + seven(t)); c, z = count(day, t % 7, b < a); out.append(("The wanted date is earlier. " if b < a else "") + c); return "\n".join(out), z
def scratch(b):
    a = dt.date(2000, 1, 1)
    if b == a or not 1900 <= b.year <= 2099: return
    z = ref(a, "Saturday", b); return z and ("Start from a known day: 1 January 2000 was a Saturday.\n" + z[0], z[1])
def drift(r):
    g, u, h, el = r.randint(2, 12), r.choice(["gains", "loses"]), r.randint(4, 11), r.randint(12, 95); s = g * el; T = (h + el) * 60 + (s if u == "gains" else -s); z = T % 1440; k = T // 1440; tr = h + el; o = [f"True time: {h}+{el}={tr} hours after midnight."]
    kk, tt = tr // 24, tr % 24
    if kk: o.append(f"Take out whole days: 24x{kk}={24 * kk}, {tr}-{24 * kk}={tt}. The true time is {tt:02d}:00.")
    H, M = divmod(s, 60); o.append(f"The clock {u} {g} minutes each hour: {g}x{el}={s} minutes." + (f" 60x{H}={60 * H}, {s}-{60 * H}={M}, so {H} h {M} min." if H else ""))
    if u == "gains":
        a = tt + H; o.append(f"It is ahead, so add: {tt}+{H}={a} hours and {M} minutes.")
        if a >= 24: o.append(f"{a}-24={a - 24}.")
        q, m = a % 24, M
    else:
        a = tt - H; o.append(f"It is behind, so subtract. Hours: {tt}-{H}={a}." + (f" Below 0, so add 24: {a}+24={a + 24}." if a < 0 else "")); a %= 24; q, m = a, 0
        if M: q = (a - 1) % 24; m = 60 - M; o.append(f"Minutes: one hour less is {q}, and 60-{M}={m}.")
    ans = f"{q:02d}:{m:02d}"; assert ans == f"{z // 60:02d}:{z % 60:02d}", (ans, z); o.append(f"The clock shows {ans}.")
    return f"A 24-hour clock {u} {g} minutes every hour. It is set right at {h:02d}:00. What time does it show after {el} true hours? Answer in 24-hour HH:MM format.", "\n".join(o), ans
def date(s): m = re.fullmatch(rf"(\d+) ({MR}) (\d+)", s); return dt.date(int(m[3]), MON.index(m[2]) + 1, int(m[1]))
def solve(q):
    X = re.findall(rf"\d{{1,2}} (?:{MR}) \d{{4}}", q); W = re.findall(rf"\b({DR})\b", q.split("Answer")[0])
    try:
        if len(X) == 2 and len(W) == 1: a, b = map(date, X); return ref(a, W[0], b) if q.index(X[0]) < q.index(W[0]) and DAYS[a.weekday()] == W[0] else None
        if len(X) == 1 and not W and len(re.findall(r"\d{4}", q)) == 1: return scratch(date(X[0]))
    except ValueError: pass
if __name__ == "__main__":
    tr, o = sys.argv[1:3]; r = random.Random(7); T = {json.loads(l)["question"] for f in ("bench/probe.jsonl", "bench/final.jsonl") for l in open(f, encoding="utf-8")}; st = C.Counter(); B = C.defaultdict(list)
    for l in open(tr, encoding="utf-8"):
        x = json.loads(l); q = x["question"]
        if x["family"] != "calendar" or q in T: continue
        z = solve(q)
        if not z: st["other style"] += 1; continue
        good = z[1] == x["answer"]; st["right" if good else "WRONG"] += 1; k = "scratch" if "Start from a known" in z[0] else "ref"
        if good: B[k, x["difficulty"]].append(dict(question=q, solution=f"{z[0]}\nANSWER: {z[1]}", family="calendar", src="method7"))
        elif st["WRONG"] < 4: print("WRONG", q, x["answer"], z)
    seen = set()
    while len(seen) < 300:
        q, s, a = drift(r)
        if q not in T and q not in seen: seen.add(q); B["drift", 4].append(dict(question=q, solution=f"{s}\nANSWER: {a}", family="calendar", src="method7"))
    sys.path.insert(0, "data_gen"); import hard; h = random.Random("calendar7")
    while len(B["ref", 4]) < 300:
        q, a, t, _ = hard.calendar(h); z = solve(q) if t == "day" else None
        if not z or q in T or q in seen: continue
        assert z[1] == a, (q, a, z); seen.add(q); B["ref", 4].append(dict(question=q, solution=f"{z[0]}\nANSWER: {a}", family="calendar", src="method7"))
    rows = [x for v in B.values() for x in v]; bad = c = 0
    for x in rows:
        for a, b in re.findall(r"(?<![\d>=x/])(-?\d+(?:[+\-x]\d+)+)=(-?\d+)", x["solution"]): c += 1; bad += eval(a.replace("x", "*")) != int(b)
    print(dict(st), {k: len(v) for k, v in sorted(B.items())}, "| sums", c, "wrong", bad); open(o, "w", encoding="utf-8", newline="\n").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
