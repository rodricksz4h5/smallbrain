"""votes.py DIR... [--key FILE]: score by number of votes (same rule as solve_fast.py), and check the adapter fingerprint"""
import json,sys,re,collections as C,random,statistics as st,os,hashlib
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import normalize_answer as N
D=[a for a in sys.argv[1:] if not a.startswith('--')];K='bench/final.jsonl' if '--final' in sys.argv else 'bench/probe.jsonl'
P={x['id']:x for x in map(json.loads,open(K,encoding='utf-8'))}
def an(t):
    m=t.upper().rfind('ANSWER:');return (t[m+7:].strip().splitlines() or [''])[0].strip() if m>=0 else ''
vk=lambda a:re.sub(r"[\s*`\"'.,;:!]+$|^[\s*`\"']+","",a).lower().replace(' ','')
def ok(a,p):
    try:return bool(a) and N(a,p['answer_type'])==N(p['answer'],p['answer_type'])
    except Exception:return False
for d in D:
    A=C.defaultdict(dict);R={}
    for l in open(d+'/generations.jsonl',encoding='utf-8'):
        g=json.loads(l);a=an(g['text']);v=vk(a);A[g['id']][g['sample']]=v;R.setdefault((g['id'],v),ok(a,P[g['id']]))
    S=sorted(next(iter(A.values())))
    def sc(f):
        a=C.defaultdict(list)
        for i,p in P.items():v=f(i);a[p['split'],p['family']].append(bool(v) and R[i,v])
        m=C.defaultdict(list);[m[k[0]].append(sum(v)/len(v)) for k,v in a.items()];m={k:sum(v)/len(v) for k,v in m.items()};return m['seen']**.3*m['harder']**.3*m['unseen']**.4,{k:round(m[k],3) for k in('seen','harder','unseen')}
    def vote(T):
        def f(i):
            a=[A[i][s] for s in T if A[i].get(s)];return C.Counter(a).most_common(1)[0][0] if a else ''
        return f
    r=random.Random(0);print(d,'rounds',len(S),'| all',tuple(sc(vote(S))),'| greedy',round(sc(vote([0]))[0],3),'| sampled mean',round(st.mean(sc(vote([s]))[0] for s in S[1:]),3),'| best possible',round(sc(lambda i:next((a for a in A[i].values() if a and R[i,a]),''))[0],3))
    print('   votes:',' '.join(f"{k}:{st.mean(sc(vote([0]+r.sample(S[1:],k-1)))[0] for _ in range(8)):.3f}" for k in(4,8,12,16,20,24,28) if k<=len(S)))
