"""Vote over attempts from several models at the same total number of attempts (offline, from saved generations)."""
import json,sys,collections as C,random,statistics as st
sys.argv=['x'];sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit');exec(open('tools/votes.py',encoding='utf-8').read().split('for d in D:')[0]);r=random.Random(0);X={};NAMES=['r5a','r7a','r7b','r4a']
for n in NAMES:
    A=C.defaultdict(dict);R={}
    for l in open(f'.cache/mo2/{n}/generations.jsonl',encoding='utf-8'):
        g=json.loads(l);a=an(g['text']);v=vk(a);A[g['id']][g['sample']]=v
        if (g['id'],v) not in R:R[g['id'],v]=ok(a,P[g['id']])
    X[n]=(A,R,sorted(next(iter(A.values()))))
B=C.defaultdict(list);[B[P[i]['split'],P[i]['family']].append(i) for i in P]
def right(plan):
    T=[(n,s) for n,k in plan for s in ([0]+r.sample(X[n][2][1:],k-1))];r.shuffle(T);o={}
    for i in P:
        a=[(X[n][0][i].get(s),n) for n,s in T];a=[z for z in a if z[0]]
        if not a:o[i]=False;continue
        b=C.Counter(z[0] for z in a).most_common(1)[0][0];o[i]=X[next(n for v,n in a if v==b)][1][i,b]
    return o
def S(o,ids=None):
    m=C.defaultdict(list)
    for k,v in B.items():m[k[0]].append(sum(o[i] for i in v)/len(v))
    m={k:sum(v)/len(v) for k,v in m.items()};return m['seen']**.3*m['harder']**.3*m['unseen']**.4,m
for t in(6,10):
    for plan in ([('r5a',t)],[('r7a',t)],[('r5a',t//2),('r7a',t//2)],[('r5a',t//2),('r7b',t//2)],[('r5a',t//2),('r4a',t//2)],[('r5a',t-2*(t//3)),('r7a',t//3),('r7b',t//3)]):
        v=[S(right(plan)) for _ in range(1 if plan==[('r5a',10)] else 16)];print(t,plan,round(st.mean(x[0] for x in v),4),'sd',round(st.pstdev([x[0] for x in v]),4),{k:round(st.mean(x[1][k] for x in v),3) for k in('seen','harder','unseen')},flush=True)
