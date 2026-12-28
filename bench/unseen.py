"""PROBE set, 'unseen' split: puzzle types absent from the public data. HELD OUT - never generate training data of these types."""
import itertools
from harder import NAMES, lst, clue_text, perms, minimise
import numpy as np


def knights(r):
    n = r.randint(3, 5); p = r.sample(NAMES, n)
    W = np.array(list(itertools.product([0, 1], repeat=n)), bool)      # True = truth-teller
    st = []
    for i in range(n):
        o = [j for j in range(n) if j != i]; k = r.randrange(5); a, b = r.sample(o, 2)
        T, S = [("%s is a liar" % p[a], ~W[:, a]), (f"{p[a]} always tells the truth", W[:, a]),
                (f"{p[a]} and {p[b]} are of the same type", W[:, a] == W[:, b]),
                (f"exactly {(m := r.randint(1, n-1))} of us {'is a liar' if m == 1 else 'are liars'}", (~W).sum(1) == m),
                (f"at least one of {p[a]} and {p[b]} is a liar", ~(W[:, a] & W[:, b]))][k]
        st.append((T, W[:, i] == S))
    ok = np.logical_and.reduce([s for _, s in st])
    if ok.sum() != 1: return knights(r)
    w = W[ok][0]; q = " ".join(f'{p[i]} says, "{st[i][0][0].upper() + st[i][0][1:]}."' for i in range(n))
    h = f"On an island, each person is either a truth-teller, who always tells the truth, or a liar, who always lies. {lst(p)} live there. {q} "
    one = [i for i in range(n) if not w[i]]
    if len(one) == 1: return h + "Who is the only liar?", p[one[0]], "name"
    if len(one) == n - 1: return h + "Who is the only truth-teller?", p[[i for i in range(n) if w[i]][0]], "name"
    return knights(r)


def ranking(r):
    n = 6; p = r.sample(NAMES, n); P = perms(n).astype(int); pos = list(range(n)); r.shuffle(pos)     # 0 = tallest
    adj, sup, end = r.choice([("taller", "tallest", "shortest"), ("older", "oldest", "youngest"), ("heavier", "heaviest", "lightest")])
    c = []
    for a, b in itertools.permutations(range(n), 2):
        if pos[a] < pos[b]: c.append((f"{p[a]} is {adj} than {p[b]}.", P[:, a] < P[:, b]))
        k = pos[b] - pos[a] - 1
        if k in (1, 2): c.append((f"{p[a]} is {adj} than {p[b]}, and exactly {'one person is' if k == 1 else 'two people are'} between them in the order.", P[:, b] - P[:, a] == k + 1))
    for a in range(n):
        if pos[a]: c.append((f"{p[a]} is not the {sup}.", P[:, a] != 0))
        if pos[a] != n - 1: c.append((f"{p[a]} is not the {end}.", P[:, a] != n - 1))
    r.shuffle(c); use = minimise(c, lambda cs: int(np.logical_and.reduce([m for _, m in cs]).sum()) if cs else len(P))
    if not use: return ranking(r)
    k = r.randrange(1, n - 1)
    return (f"Six people, {lst(p)}, are compared; no two are equal.\n{clue_text([t for t, _ in use])}\nIf they are arranged from the {sup} to the {end}, who is in position {k+1}?"), p[pos.index(k)], "name"


def venn(r):
    a, b, c, ab, bc, ac, abc, no = [r.randint(3, 20) for _ in range(8)]      # exclusive regions
    A, B, C = a+ab+ac+abc, b+ab+bc+abc, c+ac+bc+abc; T = a+b+c+ab+bc+ac+abc+no; x = r.sample("tea coffee milk juice lassi".split(), 3)
    q, v = r.choice([("exactly one of the three drinks", a+b+c), ("none of the three drinks", no), ("exactly two of the three drinks", ab+bc+ac)])
    return (f"In a survey of {T} people, {A} like {x[0]}, {B} like {x[1]} and {C} like {x[2]}. {ab+abc} like both {x[0]} and {x[1]}, {bc+abc} like both {x[1]} and {x[2]}, "
            f"{ac+abc} like both {x[0]} and {x[2]}, and {abc} like all three. How many people like {q}?"), v, "integer"


def painted(r):
    n = r.randint(3, 8); a, b, c = n, r.randint(3, 8), r.randint(3, 8); k = r.randrange(4)
    cnt = sum(1 for x in itertools.product(range(a), range(b), range(c)) if sum((v == 0) + (v == m-1) for v, m in zip(x, (a, b, c))) == k)
    return (f"A solid wooden block measuring {a} cm by {b} cm by {c} cm is painted red on all six outer faces and then cut into 1 cm cubes. "
            f"How many of the small cubes have exactly {k} red face{'s' if k != 1 else ''}?"), cnt, "integer"


def dice(r):
    f = r.sample("red blue green yellow white black".split(), 6)              # opposite pairs (0,1),(2,3),(4,5)
    G = perms(6); opp = lambda s, i, j: s[i] // 2 == s[j] // 2
    S = {tuple(sorted(tuple(sorted((g[2*k], g[2*k+1]))) for k in range(3))) for g in G.tolist()}
    c = []
    for i, j in itertools.combinations(range(6), 2):
        if i // 2 != j // 2: c.append((f"The {f[i]} face shares an edge with the {f[j]} face.", (i, j)))
    r.shuffle(c)
    use = minimise(c, lambda cs: sum(all(ij not in s for _, ij in cs) for s in S))
    if not use: return dice(r)
    x = r.randrange(6)
    return f"The six faces of a cube are painted {lst(f)}, one colour per face.\n{clue_text([t for t, _ in use])}\nWhich colour is on the face opposite the {f[x]} face?", f[x ^ 1], "word"


def matrix(r):
    k = r.randrange(4); g = lambda: r.randint(2, 12)
    F = [lambda a, b: a*b, lambda a, b: a*a+b, lambda a, b: 2*(a+b), lambda a, b: a*b-a-b][k]
    R = [(a, b, F(a, b)) for a, b in ((g(), g()) for _ in range(4))]
    return ("In the grid below, the third number of every row is obtained from the first two by the same rule.\n" + "\n".join(f"{a}  {b}  {c}" for a, b, c in R[:3]) +
            f"\n{R[3][0]}  {R[3][1]}  ?\nWhich number replaces the question mark?"), R[3][2], "integer"


def opsub(r):
    s = list("+-*/"); t = s[:]
    while any(a == b for a, b in zip(s, t)): r.shuffle(t)
    m = dict(zip(s, t)); sh = {"+": "+", "-": "-", "*": "×", "/": "÷"}
    while True:
        o = [r.choice(s) for _ in range(4)]; v = [r.randint(2, 24) for _ in range(5)]
        from fractions import Fraction as Fr
        val = eval("Fr(%d)" % v[0] + "".join(m[a] + "Fr(%d)" % b for a, b in zip(o, v[1:])))
        if val.denominator == 1 and abs(val) < 500 and len(set(o)) >= 3: break
    e = str(v[0]) + "".join(f" {sh[a]} {b}" for a, b in zip(o, v[1:]))
    return "If " + ", ".join(f"'{sh[a]}' means '{sh[b]}'" for a, b in m.items()) + f", then what is the value of {e}? Apply the usual order of operations after replacing the signs.", int(val), "integer"


def machine(r):
    w = r.sample(range(10, 99), 6); step = r.randint(2, 4); x = w[:]; asc = r.random() < .5
    for i in range(step):
        j = x.index((min if asc else max)(x[i:])); x.insert(i, x.pop(j))
    k = r.randint(2, 6)
    return (f"A number machine rearranges a list step by step. In step 1 it moves the {'smallest' if asc else 'largest'} number to the first place, shifting the others right without changing their order. "
            f"In step 2 it moves the {'smallest' if asc else 'largest'} of the remaining numbers to the second place in the same way, and so on; a number already in its place stays there and the step still counts. "
            f"The input is: {' '.join(map(str, w))}. After step {step}, which number is in position {k} from the left?"), x[k-1], "integer"


def balance(r):
    v = r.sample(range(2, 15), 3); f = r.sample("mango apple orange guava lemon".split(), 3)
    def eq():
        c = [r.randint(1, 3) for _ in range(3)]; c[r.randrange(3)] = 0; return c
    E = [eq() for _ in range(3)]
    if round(abs(np.linalg.det(np.array(E, float)))) == 0: return balance(r)
    t = lambda c: " and ".join(f"{k} {n}{'s' if k > 1 else ''}" for k, n in zip(c, f) if k)
    q = [r.randint(1, 4) for _ in range(3)]
    return " ".join(f"{t(c)[0].upper()+t(c)[1:]} together cost ₹{sum(a*b for a, b in zip(c, v))}." for c in E) + f" What is the total cost in rupees of {t(q).replace(' and ', ', ', 1)}?", sum(a*b for a, b in zip(q, v)), "integer"


def gridpath(r):
    a, b = r.randint(3, 5), r.randint(3, 5); bl = (r.randint(1, a-1), r.randint(1, b-1)); d = {}
    for i in range(a+1):
        for j in range(b+1): d[i, j] = 0 if (i, j) == bl else 1 if i == j == 0 else d.get((i-1, j), 0) + d.get((i, j-1), 0)
    return (f"A city has a rectangular street grid. An ant starts at crossing (0, 0) and wants to reach crossing ({a}, {b}), each move going exactly one crossing right (first number +1) or one crossing up (second number +1). "
            f"Crossing {bl} is closed. How many different routes are possible?"), d[a, b], "integer"


def tournament(r):
    n = 4; p = r.sample(NAMES, n); G = list(itertools.combinations(range(n), 2)); res = [r.choice([0, 1, 2]) for _ in G]
    def pts(x):
        s = [0]*n
        for (i, j), y in zip(G, x):
            if y == 2: s[i] += 1; s[j] += 1
            else: s[(i, j)[y]] += 3
        return s
    s = pts(res); hid = r.randrange(6); known = [k for k in range(6) if k != hid]; r.shuffle(known)
    sols = [x for x in itertools.product(range(3), repeat=6) if pts(x) == s]
    i, j = G[hid]; use = []
    for k in known:
        if len({x[hid] for x in sols}) == 1: break
        use.append(k); sols = [x for x in sols if x[k] == res[k]]
    if len({x[hid] for x in sols}) != 1 or res[hid] == 2: return tournament(r)
    nm = lambda k: (f"{p[G[k][0]]} and {p[G[k][1]]} drew." if res[k] == 2 else f"{p[G[k][res[k]]]} beat {p[G[k][1-res[k]]]}.")
    return (f"{lst(p)} played a chess league in which everyone met everyone else once. A win gave 3 points, a draw 1 point each and a loss 0. The final points were " +
            lst([f"{a} {b}" for a, b in zip(p, s)]) + ". " + " ".join(map(nm, use)) + f" The game between {p[i]} and {p[j]} was not a draw. Who won it?"), p[G[hid][res[hid]]], "name"


def syllogism(r):
    X = r.sample("poets dancers pilots chefs singers judges".split(), 3); a, b, c = X
    V = [(f"All {a} are {b}. All {b} are {c}.", f"all {a} are {c}", "yes"), (f"All {a} are {b}. No {b} are {c}.", f"some {a} are {c}", "no"),
         (f"All {a} are {b}. Some {b} are {c}.", f"some {a} are {c}", "unknown"), (f"No {a} are {b}. All {c} are {b}.", f"some {c} are {a}", "no"),
         (f"Some {a} are {b}. All {b} are {c}.", f"some {a} are {c}", "yes"), (f"All {a} are {c}. All {b} are {c}.", f"some {a} are {b}", "unknown")]
    s, q, v = r.choice(V)
    return f"Assume these statements are true and that each group has at least one member. {s} Is it true that {q}? Answer yes if it must be true, no if it must be false, and unknown if it cannot be determined.", v, "word"


FAMILIES = dict(knights=knights, ranking=ranking, venn=venn, painted=painted, dice=dice, matrix=matrix, opsub=opsub, machine=machine, balance=balance, gridpath=gridpath, tournament=tournament, syllogism=syllogism)
