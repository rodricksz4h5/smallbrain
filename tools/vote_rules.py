"""Compare vote-counting rules on stored attempts. Rules use only the model's own output (answer line, length), never the puzzle text."""
import json,sys,re,collections as C,random,statistics as st
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import normalize_answer as N
P={x['id']:x for x in map(json.loads,open('bench/probe.jsonl',encoding='utf-8'))}
def an(t):
    m=t.upper().rfind('ANSWER:');return (t[m+7:].strip().splitlines() or [''])[0].strip() if m>=0 else ''
vk=lambda a:re.sub(r"[\s*`\"'.,;:!]+$|^[\s*`\"']+","",a).lower().replace(' ','')
def ok(a,p):
    try:return bool(a) and N(a,p['answer_type'])==N(p['answer'],p['answer_type'])
    except Exception:return False
RULES={'plain':lambda n,m:1,'short x1/len':lambda n,m:1/(n+50),'short sqrt':lambda n,m:(n+50)**-.5,'mild (rel. to median)^-0.5':lambda n,m:(n/m)**-.5 if m else 1,'long sqrt':lambda n,m:(n+50)**.5,'drop >700 tokens':lambda n,m:.3 if n>700 else 1}
tot=C.defaultdict(list)
for d in sys.argv[1:]:
    A=C.defaultdict(list);R={}
    for l in open(d+'/generations.jsonl',encoding='utf-8'):
        g=json.loads(l);a=an(g['text']);v=vk(a)
        if g['sample']<100:A[g['id']].append((g['sample'],v,g['n_tokens']))
        R.setdefault((g['id'],v),ok(a,P[g['id']]))
    for x in A.values():x.sort()
    def sc(w,skip=False):
        a=C.defaultdict(list)
        for i,p in P.items():
            v=[(s,x,n) for s,x,n in A[i] if x and not(skip and s==0)];b=''
            if v:
                m=st.median(n for *_,n in v);c=C.defaultdict(float)
                for s,x,n in v:c[x]+=w(n,m)
                b=max(c,key=lambda k:(round(c[k],9),-next(s for s,x,_ in v if x==k)))
            a[p['split'],p['family']].append(bool(b) and R[i,b])
        m=C.defaultdict(list);[m[k[0]].append(sum(v)/len(v)) for k,v in a.items()];m={k:sum(v)/len(v) for k,v in m.items()};return m['seen']**.3*m['harder']**.3*m['unseen']**.4
    r={k:sc(w) for k,w in RULES.items()};[tot[k].append(v-r['plain']) for k,v in r.items()];print(d.split('/')[-1],{k:round(v,4) for k,v in r.items()})
    # how reliable is a vote share?
    B=C.defaultdict(list)
    for i in P:
        v=[x for _,x,_ in A[i] if x]
        if v:x,c=C.Counter(v).most_common(1)[0];B[int(10*c/len(A[i]))].append(R[i,x])
    print('   right when the winner has this share of votes:',{f"{10*k}%":f"{sum(v)/len(v):.2f} (n={len(v)})" for k,v in sorted(B.items())})
print('mean gain over plain',{k:round(st.mean(v),4) for k,v in tot.items()})
