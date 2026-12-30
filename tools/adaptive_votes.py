"""Same total work, spent differently: puzzles whose attempts already agree get no more attempts. Offline, from saved generations.
Work is counted in generated tokens. adaptive_votes.py RUN_DIR"""
import json,sys,collections as C,random,statistics as st
D0=sys.argv[1];sys.argv=['x'];sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit');exec(open('tools/votes.py',encoding='utf-8').read().split('for d in D:')[0]);A=C.defaultdict(dict);R={}
for l in open(D0+'/generations.jsonl',encoding='utf-8'):
    g=json.loads(l);a=an(g['text']);v=vk(a) if a else '';A[g['id']][g['sample']]=(v,g['n_tokens'])
    if v and (g['id'],v) not in R:R[g['id'],v]=ok(a,P[g['id']])
K=sorted(next(iter(A.values())));B=C.defaultdict(list);[B[P[i]['split'],P[i]['family']].append(i) for i in P];full=sum(t for i in A for _,t in A[i].values())/len(K)
def score(o):
    m=C.defaultdict(list);[m[k[0]].append(sum(o[i] for i in v)/len(v)) for k,v in B.items()];m={k:sum(v)/len(v) for k,v in m.items()};return m['seen']**.3*m['harder']**.3*m['unseen']**.4
def run(rule,budget,r):
    live=list(P);V={i:[] for i in P};used=0;S=[K[0]]+r.sample(K[1:],len(K)-1);n=0
    for s in S:
        cost=sum(A[i][s][1] for i in live)
        if used+cost>budget*full*1.0001:
            r.shuffle(live);cut=[];                                   # the last round is only partly done: not used
            break
        used+=cost;n+=1
        for i in live:V[i].append(A[i][s][0])
        live=[i for i in live if not rule(V[i])]
        if not live:break
    o={}
    for i in P:
        a=[v for v in V[i] if v];o[i]=bool(a) and R[i,C.Counter(a).most_common(1)[0][0]]
    return score(o),used/full,n,len(live)
def lead(k,m):                                                       # stop when the leader is k votes ahead of the second and at least m attempts were made
    def f(v):
        c=C.Counter(x for x in v if x).most_common(2);return len(v)>=m and bool(c) and c[0][1]-(c[1][1] if len(c)>1 else 0)>=k
    return f
print(D0,'rounds',len(K))
for b in(5,6,8,10):
    for name,f in (('same for all',lambda v:False),('lead 2',lead(2,2)),('lead 3',lead(3,3)),('lead 4',lead(4,4)),('lead 5',lead(5,5))):
        r=random.Random(1);z=[run(f,b,r) for _ in range(14)];print('budget',b,name.ljust(13),'S',round(st.mean(x[0] for x in z),4),'sd',round(st.pstdev([x[0] for x in z]),4),'work',round(st.mean(x[1] for x in z),2),'max attempts',round(st.mean(x[2] for x in z),1),'still open',round(st.mean(x[3] for x in z)),flush=True)
