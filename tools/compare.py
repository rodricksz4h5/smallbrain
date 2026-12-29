"""compare.py NEW OLD [final]: two models with voting at equal numbers of attempts, with a bootstrap over puzzles"""
import json,sys,re,collections as C,random,statistics as st
args=sys.argv[1:];src=open('tools/votes.py',encoding='utf-8').read();sys.argv=['x']+(['--final'] if 'final' in args else []);sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit');exec(src.split('for d in D:')[0]);n1,n2=args[:2]
def load(d):
    A=C.defaultdict(dict);R={}
    for l in open(d+'/generations.jsonl',encoding='utf-8'):
        g=json.loads(l);v=vk(an(g['text']));A[g['id']][g['sample']]=v;R.setdefault((g['id'],v),ok(an(g['text']),P[g['id']]))
    return A,R,sorted(next(iter(A.values())))
X={n:load(n) for n in(n1,n2)};r=random.Random(0)
def right(n,T):
    A,R,_=X[n];o={}
    for i in P:
        a=[A[i][s] for s in T if A[i].get(s)];b=C.Counter(a).most_common(1)[0][0] if a else '';o[i]=bool(b) and R[i,b]
    return o
def S(o,ids=None):
    a=C.defaultdict(list);[a[P[i]['split'],P[i]['family']].append(o[i]) for i in (ids or P)];m=C.defaultdict(list);[m[k[0]].append(sum(v)/len(v)) for k,v in a.items()];m={k:sum(v)/len(v) for k,v in m.items()};return m['seen']**.3*m['harder']**.3*m['unseen']**.4,{k:round(m[k],3) for k in('seen','harder','unseen')}
K=min(len(X[n][2]) for n in X)
def subs(n):return [X[n][2]] if len(X[n][2])==K else [[0]+r.sample(X[n][2][1:],K-1) for _ in range(12)]
Z={n:[right(n,T) for T in subs(n)] for n in X}
for n in X:v=[S(o) for o in Z[n]];print(n.split('/')[-1],'rounds',len(X[n][2]),'| at',K,round(st.mean(x[0] for x in v),4),{k:round(st.mean(x[1][k] for x in v),3) for k in('seen','harder','unseen')},'| at 1, 4, 8:',[round(st.mean(S(right(n,[0]+r.sample(X[n][2][1:],k-1)))[0] for _ in range(8)),3) for k in(1,4,8) if k<=K])
B=C.defaultdict(list);[B[P[i]['split'],P[i]['family']].append(i) for i in P];D=[]
for t in range(600):ids=[i for v in B.values() for i in r.choices(v,k=len(v))];D.append(S(r.choice(Z[n1]),ids)[0]-S(r.choice(Z[n2]),ids)[0])
D.sort();print('difference',round(st.mean(D),4),'95%',round(D[15],3),round(D[584],3),'chance better',round(sum(d>0 for d in D)/600,2))
m=lambda n,v:sum(sum(o[i] for i in v) for o in Z[n])/len(Z[n]);print('by type (new, old):',{k[0][:2]+'/'+k[1]:(round(m(n1,v)),round(m(n2,v))) for k,v in sorted(B.items(),key=lambda z:m(n1,z[1])-m(n2,z[1]))})
