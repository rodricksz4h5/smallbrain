import sys,random,collections as C,json
sys.path[:0]=['data_gen','starter_kit/small_brain_big_reasoning_starter_kit']
from families2 import FAMILIES as F2
from evaluate import normalize_answer as N
P={json.loads(l)['family'] for l in open('bench/probe.jsonl',encoding='utf-8')};print('types',len(F2),'shared with probe',set(F2)&P)
for f,g in F2.items():
    r=random.Random(1);S=[g(r) for _ in range(800)];assert all(N(str(a),t) for _,a,t in S),f;a=C.Counter(str(x[1]) for x in S).most_common(1)[0]
    print(f"{f:11} unique {len({x[0] for x in S})}/800 top answer {a[0]} {a[1]/8:.0f}%  | {S[0][0][:230]} => {S[0][1]}")
