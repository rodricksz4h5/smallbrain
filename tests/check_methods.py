"""Every sum written in the method solutions must be true (whole expressions, left to right with x before + and -)."""
import collections as C, json, re, sys
bad, n = [], 0
for l in open(sys.argv[1], encoding="utf-8"):
    x = json.loads(l); s = x["solution"]
    for c in re.findall(r"(?<![\w.:])-?\d+(?: ?[-+x] ?-?\d+)*(?: = -?\d+(?: ?[-+x] ?-?\d+)*)+(?:, \d+)*(?![\d:]| ?[-+x] ?\d)", s):
        t = c.split(" = "); v = [eval(re.split(", ", e)[-1 if k else 0].replace("x", "*")) for k, e in enumerate(t)]; n += 1        # running totals end in the sum
        if len(set(v)) > 1: bad.append((c, v))
print("sums checked", n, "wrong", len(bad), bad[:6]); assert not bad; print("METHODS OK")
