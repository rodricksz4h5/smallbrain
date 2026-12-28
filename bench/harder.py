"""PROBE set, 'harder' split: the 8 public families above difficulty 3. Never used for training."""
import itertools, math, datetime as dt
from functools import lru_cache
import numpy as np

NAMES = "Aarav Aditya Ananya Arjun Asha Bhavna Dev Divya Diya Farhan Fatima Gaurav Harini Imran Isha Kabir Karthik Kavya Manav Meera Neha Nikhil Nisha Omkar Pooja Priya Rahul Ravi Riya Rohan Shreya Siddharth Sneha Tanvi Tarun Varun Vikram Zoya".split()
MALE = set("Aarav Aditya Arjun Dev Farhan Gaurav Imran Kabir Karthik Manav Nikhil Omkar Rahul Ravi Rohan Siddharth Tarun Varun Vikram".split())
HINT = {"name": "Answer with just the name.", "integer": "Answer with just the integer.",
        "decimal": "Answer with just the number, rounded to 2 decimal places if needed.",
        "day": "Answer with just the day of the week.",
        "direction": "Answer with just the direction (e.g. North, South-West).",
        "word": "Answer with just the word.", "sequence": "Answer with just the term, no spaces.",
        "time": "Answer in 24-hour HH:MM format."}
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
ORD = "zeroth first second third fourth fifth sixth seventh eighth ninth".split()


def lst(x):
    return ", ".join(x[:-1]) + " and " + x[-1]


def clue_text(cs):
    return "\n".join(f"{i}. {c}" for i, c in enumerate(cs, 1))


@lru_cache(None)
def perms(n):
    return np.array(list(itertools.permutations(range(n))), dtype=np.int8)


def minimise(cands, count):
    """Greedy: add clues until unique, then drop redundant ones. cands: list of (text, constraint)."""
    use = []
    best = None
    for c in cands:
        n = count(use + [c])
        if best is None or n < best:
            use.append(c); best = n
        if best == 1:
            break
    if best != 1:
        return None
    for c in list(use):
        rest = [u for u in use if u is not c]
        if count(rest) == 1:
            use = rest
    return use


def seating(r):
    circ = r.random() < .5
    n = 8
    ppl = r.sample(NAMES, n)
    P = perms(n - 1) + 1 if circ else perms(n)
    if circ:
        P = np.hstack([np.zeros((len(P), 1), np.int8), P])
    P = P.astype(int)
    pos = list(range(n))
    r.shuffle(pos)
    if circ:                                  # seat numbers clockwise; person 0 fixed at seat 0
        pos = [(p - pos[0]) % n for p in pos]
    c = []
    for a, b in itertools.permutations(range(n), 2):
        A, B, d = P[:, a], P[:, b], pos[a] - pos[b]
        if circ:                              # facing centre: clockwise neighbour is on the left
            d %= n
            if 1 <= d <= 3:
                t = "immediately" if d == 1 else ORD[d]
                c.append((f"{ppl[a]} sits {t} to the left of {ppl[b]}.", (A - B) % n == d))
            if 5 <= d <= 7:
                t = "immediately" if d == 7 else ORD[8 - d]
                c.append((f"{ppl[a]} sits {t} to the right of {ppl[b]}.", (A - B) % n == d))
            if d == 4 and a < b:
                c.append((f"{ppl[a]} sits directly opposite {ppl[b]}.", (A - B) % n == 4))
            if d not in (1, 7) and a < b:
                c.append((f"{ppl[a]} is not an immediate neighbour of {ppl[b]}.", ~np.isin((A - B) % n, (1, 7))))
        else:                                 # facing north: left end = seat 0
            if -3 <= d <= -1:
                t = "immediately" if d == -1 else ORD[-d]
                c.append((f"{ppl[a]} sits {t} to the left of {ppl[b]}.", B - A == -d))
            if d < 0:
                c.append((f"{ppl[a]} sits somewhere to the left of {ppl[b]}.", A < B))
            if a < b and abs(d) >= 2:
                c.append((f"Exactly {abs(d)-1} {'person sits' if abs(d)==2 else 'people sit'} between {ppl[a]} and {ppl[b]}.", abs(A - B) == abs(d)))
    if not circ:
        for a in range(n):
            if pos[a] in (0, n - 1):
                c.append((f"{ppl[a]} sits at one of the two ends of the row.", np.isin(P[:, a], (0, n - 1))))
            else:
                c.append((f"{ppl[a]} does not sit at either end of the row.", ~np.isin(P[:, a], (0, n - 1))))
    r.shuffle(c)
    cnt = lambda cs: int(np.logical_and.reduce([m for _, m in cs]).sum()) if cs else len(P)
    use = minimise(c, cnt)
    if not use:
        return seating(r)
    r.shuffle(use)
    at = {p: ppl[i] for i, p in enumerate(pos)}
    if circ:
        k, x = r.randint(2, 3), r.randrange(n)
        side = r.choice(["left", "right"])
        ans = at[(pos[x] + (k if side == "left" else -k)) % n]
        q = f"Who sits {ORD[k]} to the {side} of {ppl[x]}?"
        head = f"Eight friends, {lst(ppl)}, sit around a circular table, equally spaced and all facing the centre. Left and right are from each person's own point of view."
        pre = " 'Second to the left of X' means two seats away on X's left (similarly for third, and for the right)."
    else:
        k = r.randint(2, 7)
        ans = at[k - 1]
        q = f"Who sits {ORD[k]} from the left end?"
        head = f"Eight friends, {lst(ppl)}, sit in a single row of 8 seats, all facing north. Left and right are from the point of view of the people seated."
        pre = " 'Second to the left of X' means two seats away on X's left (similarly for third). 'Somewhere to the left' means any seat to the left."
    return f"{head}{pre}\n\n{clue_text([t for t, _ in use])}\n\n{q}", ans, "name"


def scheduling(r):
    n = 6
    ppl, days = r.sample(NAMES, n), DAYS[:n]
    subj = r.sample("Biology Chemistry History Physics Economics Geography English Sanskrit".split(), n)
    city = r.sample("Bhopal Jaipur Mumbai Pune Delhi Indore Nagpur Lucknow Hyderabad".split(), n)
    P = perms(n).astype(int)
    pos = [list(range(n)) for _ in range(3)]
    for p in pos:
        r.shuffle(p)
    lab = [[f"{x}'s exam" for x in ppl], [f"the {x} exam" for x in subj], [f"the exam in {x}" for x in city]]
    cap = lambda s: s[0].upper() + s[1:]
    c = []
    for g, h in itertools.product(range(3), repeat=2):
        for a, b in itertools.product(range(n), repeat=2):
            if g == h and a == b:
                continue
            d = pos[g][a] - pos[h][b]
            L, M = lab[g][a], lab[h][b]
            if g < h and d == 0:
                c.append((f"{cap(L)} is on the same day as {M}.", (g, a, h, b, "eq", 0)))
            if d == -1:
                c.append((f"{cap(L)} is on the day immediately before {M}.", (g, a, h, b, "eq", -1)))
            if d < 0:
                c.append((f"{cap(L)} is on an earlier day than {M}.", (g, a, h, b, "lt", 0)))
            if g <= h and abs(d) in (2, 3):
                k = abs(d) - 1
                c.append((f"There {'is exactly one day' if k==1 else 'are exactly two days'} between {L} and {M}.", (g, a, h, b, "abs", abs(d))))
    r.shuffle(c)
    N = len(P)

    def count(cs):
        U = [np.ones(N, bool) for _ in range(3)]
        X = {(0, 1): np.ones((N, N), np.float64), (1, 2): np.ones((N, N)), (0, 2): np.ones((N, N))}
        for _, (g, a, h, b, op, k) in cs:
            A, B = P[:, a], P[:, b]
            f = lambda D: D == k if op == "eq" else D < 0 if op == "lt" else abs(D) == k
            if g == h:
                U[g] &= f(A - B)
            elif g < h:
                X[g, h] *= f(A[:, None] - B[None])
            else:
                X[h, g] *= f(A[None] - B[:, None])
        i, j, k_ = (np.flatnonzero(u) for u in U)
        if not (len(i) and len(j) and len(k_)):
            return 0
        return int(round(((X[0, 1][np.ix_(i, j)] @ X[1, 2][np.ix_(j, k_)]) * X[0, 2][np.ix_(i, k_)]).sum()))
    use = minimise(c, count)
    if not use:
        return scheduling(r)
    r.shuffle(use)
    g, h = r.sample(range(3), 2)
    a = r.randrange(n)
    d = pos[g][a]
    b = pos[h].index(d)
    if r.random() < .34:
        q, ans, t = f"On which day is {lab[g][a]}?", days[d], "day"
    else:
        q = [f"Whose exam is on the same day as {lab[g][a]}?", f"Which subject's exam is on the same day as {lab[g][a]}?",
             f"In which city is the exam that is on the same day as {lab[g][a]}?"][h]
        ans, t = [ppl, subj, city][h][b], ["name", "word", "word"][h]
    s = (f"Six students, {lst(ppl)}, each write one exam on six different days from Monday to Saturday, one exam per day. "
         f"Each writes a different subject ({lst(subj)}) in a different city ({lst(city)}).\nClues:\n{clue_text([t_ for t_, _ in use])}\n{q}")
    return s, ans, t


def blood(r):
    """Random 3-4 generation tree; every parent/marriage link is stated, so the relation is fully determined."""
    pool = {"M": sorted(MALE), "F": [n for n in NAMES if n not in MALE]}
    for v in pool.values():
        r.shuffle(v)
    left = [14]
    sex, par, sp, gen = {}, {}, {}, {}

    def new(s, g):
        left[0] -= 1; x = pool[s].pop(); sex[x] = s; gen[x] = g; return x

    def couple(x, g):
        y = new("F" if sex[x] == "M" else "M", g); sp[x] = y; sp[y] = x
        return y
    root = new("M", 0); couple(root, 0)
    layer, depth = [root], r.choice([2, 3])
    for g in range(1, depth + 1):
        nxt = []
        for x in layer:
            for _ in range(2 if g < 3 and left[0] > 4 else 1):
                if left[0] < 2:
                    break
                k = new(r.choice("MF"), g); par[k] = {x, sp[x]}
                if g < depth:
                    couple(k, g)
                nxt.append(k)
        layer = [k for k in nxt if k in sp]
    sib = lambda x: {y for y in par if y != x and x in par and par[y] == par[x]}
    kids = lambda x: {y for y in par if x in par[y]}

    def rel(a, b):                            # what a is to b
        m = sex[a] == "M"
        pa = par.get(b, set())
        if sp.get(b) == a: return "husband" if m else "wife"
        if a in pa: return "father" if m else "mother"
        if a in kids(b): return "son" if m else "daughter"
        if a in sib(b): return "brother" if m else "sister"
        gp = set().union(*[par.get(p, set()) for p in pa]) if pa else set()
        if a in gp: return "grandfather" if m else "grandmother"
        if b in set().union(*[par.get(p, set()) for p in par.get(a, set())], set()): return "grandson" if m else "granddaughter"
        unc = set().union(*[sib(p) for p in pa], set())
        if a in unc or sp.get(a) in unc: return "uncle" if m else "aunt"
        unc2 = set().union(*[sib(p) for p in par.get(a, set())], set())
        if b in unc2 or sp.get(b) in unc2: return "nephew" if m else "niece"
        if any(par.get(a, {0}) & {u} for u in unc): return "cousin"
        s = sp.get(b)
        if s and a in par.get(s, set()): return "father-in-law" if m else "mother-in-law"
        if sp.get(a) in kids(b): return "son-in-law" if m else "daughter-in-law"
        if (s and a in sib(s)) or sp.get(a) in sib(b) or (s and sp.get(a) in sib(s)): return "brother-in-law" if m else "sister-in-law"
        return None
    hard = {"cousin", "uncle", "aunt", "nephew", "niece", "grandfather", "grandmother", "grandson", "granddaughter",
            "father-in-law", "mother-in-law", "son-in-law", "daughter-in-law", "brother-in-law", "sister-in-law"}
    pairs = [(a, b, rel(a, b)) for a in sex for b in sex if a != b and rel(a, b) in hard]
    a, b, ans = r.choice(pairs)
    st = []
    for x, y in sp.items():
        if sex[x] == "M":
            st.append(f"{x} is the husband of {y}." if r.random() < .5 else f"{y} is the wife of {x}.")
    for k, ps in par.items():
        p = r.choice(sorted(ps))
        st.append(f"{k} is the {'son' if sex[k]=='M' else 'daughter'} of {p}." if r.random() < .6 or k not in sp
                  else f"{p} is the {'father' if sex[p]=='M' else 'mother'} of {k}.")
    r.shuffle(st)
    voc = "father, mother, son, daughter, brother, sister, grandfather, grandmother, grandson, granddaughter, uncle, aunt, nephew, niece, husband, wife, cousin, father-in-law, mother-in-law, son-in-law, daughter-in-law, brother-in-law, sister-in-law"
    return (f"In a joint family, the following is known. {' '.join(st)} Assume every marriage is between a man and a woman, nobody has married more than once, "
            f"there are no step- or half-relations, and there are no family links other than those implied by the statements. What is {a} to {b}? "
            f"Complete the sentence \"{a} is {b}'s ____.\" Choose one word from: {voc}."), ans, "word"


DV = {"North": (0, 1), "East": (1, 0), "South": (0, -1), "West": (-1, 0)}
D4 = list(DV)


def compass(x, y):
    return "-".join([w for w in ("North" if y > 0 else "South" if y < 0 else "", "East" if x > 0 else "West" if x < 0 else "") if w])


def direction(r):
    n = r.sample(NAMES, 2)
    pos, txt = [], []
    for w in n:
        d = r.randrange(4); x = y = 0; s = []
        for i in range(r.randint(6, 8)):
            k = r.randint(2, 15)
            if i:
                t = r.choice(["left", "right"]); d = (d + (1 if t == "right" else -1)) % 4
                s.append(f"Then {w} turns {t} and walks {k} km.")
            else:
                s.append(f"{w} walks {k} km towards the {D4[d]}.")
            x += DV[D4[d]][0] * k; y += DV[D4[d]][1] * k
        pos.append((x, y)); txt.append(" ".join(s))
    dx, dy = pos[0][0] - pos[1][0], pos[0][1] - pos[1][1]
    if (dx, dy) == (0, 0):
        return direction(r)
    h = math.isqrt(dx * dx + dy * dy)
    q = f"{n[0]} and {n[1]} both start from the same bus stop. {txt[0]} {txt[1]} At the end, "
    if h * h == dx * dx + dy * dy:
        return q + f"what is the straight-line distance (in km) between {n[0]} and {n[1]}?", h, "integer"
    return q + f"in which direction is {n[0]} from {n[1]}?", compass(dx, dy), "direction"


WORDS = "PLANET GARDEN SILVER MARKET WINDOW BRIDGE CAMERA DOCTOR FLOWER JUNGLE LAPTOP MONKEY ORANGE PENCIL ROCKET TEMPLE VIOLET WINTER THUNDER KITCHEN CRICKET JOURNEY HARVEST".split()


def coding(r):
    a, b = r.choice([1, 2, 3, 4, -1, -2, -3]), r.choice([1, 2, -1, -2])
    rev, opp = r.random() < .6, r.random() < .5

    def f(w):
        v = [ord(c) - 65 for c in w]
        if opp: v = [25 - x for x in v]
        if rev: v = v[::-1]
        return "".join(chr((x + a + b * i) % 26 + 65) for i, x in enumerate(v))
    w = r.sample(WORDS, 4)
    return (f"In a code language every word is coded by the same fixed procedure, applied to its letters. Letters are counted with wrap-around (after Z comes A). "
            f"{w[0]} is written as {f(w[0])}, {w[1]} is written as {f(w[1])} and {w[2]} is written as {f(w[2])}. Using the same procedure, what is the code for {w[3]}?"), f(w[3]), "sequence"


def series(r):
    k = r.randrange(4)
    if k == 0:                                # constant third difference
        a, b, c, d = r.randint(1, 20), r.randint(1, 9), r.randint(1, 6), r.randint(1, 4); s = []
        for _ in range(8): s.append(a); a += b; b += c; c += d
    elif k == 1:                              # interleaved
        a, b, m, p = r.randint(2, 9), r.randint(20, 60), r.choice([2, 3]), r.randint(3, 9); s = []
        for _ in range(5): s += [a, b]; a = a * m + 1; b -= p
        s = s[:9]
    elif k == 2:                              # alternate x m, + p
        a, m, p = r.randint(2, 6), r.choice([2, 3]), r.randint(3, 9); s = [a]
        for i in range(7): s.append(s[-1] * m if i % 2 == 0 else s[-1] + p)
    else:                                     # t(n) = t(n-1) + t(n-2) + c
        a, b, c = r.randint(1, 9), r.randint(2, 12), r.randint(1, 6); s = [a, b]
        for _ in range(6): s.append(s[-1] + s[-2] + c)
    return f"What comes next in the series {', '.join(map(str, s[:-1]))}, ...?", s[-1], "integer"


def calendar(r):
    k = r.randrange(3)
    if k == 0:
        g, h0, days = r.randint(2, 9), r.randint(5, 11), r.randint(2, 5)
        el = days * 24 + r.randint(1, 11)
        t = el * 60 + g * el                  # clock gains g min per true hour
        T = (h0 * 60 + t) % 1440
        return (f"A 24-hour digital clock gains {g} minutes in every true hour. It is set correctly at {h0:02d}:00 on a Monday. "
                f"What time does it show when exactly {el} true hours have passed?"), f"{T//60:02d}:{T%60:02d}", "time"
    if k == 1:
        a = dt.date(r.randint(1990, 2030), r.randint(1, 12), r.randint(1, 28)); b = a + dt.timedelta(r.randint(700, 2600))
        f = lambda d: f"{d.day} {d.strftime('%B %Y')}"
        return f"Given that {f(a)} is a {DAYS[a.weekday()]}, find the day of the week of {f(b)}. Use the Gregorian calendar.", DAYS[b.weekday()], "day"
    y, m, wd, kth = r.randint(2001, 2040), r.randint(1, 12), r.randrange(7), r.randint(2, 4)
    o = r.choice([i for i in range(7)])
    first = dt.date(y, m, 1); nx = m % 12 + 1; first2 = dt.date(y + (m == 12), nx, 1)
    date = 1 + (wd - first2.weekday()) % 7 + 7 * (kth - 1)
    mn = lambda d: d.strftime("%B")
    return (f"In the year {y}, {mn(first)} {1 + (o - first.weekday()) % 7} is a {DAYS[o]}. On what date of the following month ({mn(first2)}) "
            f"does the {ORD[kth]} {DAYS[wd]} of that month fall? Use the Gregorian calendar."), date, "integer"


def arith(r):
    from fractions import Fraction as F
    k = r.randrange(4)
    if k == 0:
        a, b, c, t = r.randint(10, 20), r.randint(12, 30), r.randint(25, 60), r.randint(2, 4)
        rem = 1 - t * (F(1, a) + F(1, b)); v = t + rem / (F(1, a) - F(1, c)) if rem > 0 else 0
        return (f"Pipe A fills a tank in {a} hours and pipe B fills it in {b} hours, while pipe C empties the full tank in {c} hours. Starting with an empty tank, A and B run together for {t} hours; "
                f"then B is closed and C is opened while A keeps running. How many hours after the start is the tank full?"), num(v), "decimal"
    if k == 1:
        m, d1, d2, p = r.choice([40, 50, 60, 80]), r.choice([5, 10, 15]), r.choice([10, 20]), r.randint(2, 9) * 100
        s = F(100 + m, 100) * F(100 - d1, 100) * F(100 - d2, 100) - 1
        if s <= 0: return arith(r)
        return (f"A trader marks an article {m}% above cost and sells it after two successive discounts of {d1}% and {d2}%, making a profit of ₹{p}. What is the cost price in rupees?"), num(p / s), "decimal"
    if k == 2:
        L, M, u, v = r.randint(10, 30) * 10, r.randint(10, 30) * 10, r.randint(8, 16) * 5, r.randint(4, 7) * 5
        t1, t2 = F(L + M) / (F(u + v) * F(5, 18)), F(L + M) / (F(u - v) * F(5, 18)) if u > v else 0
        if not t2: return arith(r)
        return (f"Two trains of lengths {L} m and {M} m run on parallel tracks at {u} km/h and {v} km/h. How many more seconds do they take to completely cross each other when moving in the same direction than when moving in opposite directions?"), num(t2 - t1), "decimal"
    n, a, w, x = r.randint(8, 20), r.randint(30, 50), r.randint(2, 5), r.randint(50, 90)
    v = F(n * a + x, n + 1); w_ = F(n * a + x - 2 * w * 10, n - 1)
    return (f"The average of {n} numbers is {a}. The number {x} is added to the list. Then two numbers whose sum is {20*w} are removed. What is the average of the remaining numbers?"), num(w_), "decimal"


def num(v):
    from fractions import Fraction as F
    v = F(v); q = math.floor(abs(v) * 100 + F(1, 2)); s = f"{q//100}.{q%100:02d}".rstrip("0").rstrip(".")
    return ("-" if v < 0 and q else "") + s


FAMILIES = dict(seating=seating, blood=blood, scheduling=scheduling, direction=direction, coding=coding, series=series, calendar=calendar, arith=arith)
