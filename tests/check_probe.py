"""Independent check: re-solve from the puzzle TEXT only (no generator internals)."""
import json,re,sys,itertools as I,collections as C
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import normalize_answer as N, score
P=[json.loads(l) for l in open('bench/probe.jsonl',encoding='utf-8')]
bad=[p['id'] for p in P if not N(p['answer'],p['answer_type'])]; print('unparseable answers:',bad)
o,s,_=score({p['id']:p['answer'] for p in P},P); print('gold scores',o,s)
O={'immediately':1,'second':2,'third':3}; ORD='zeroth first second third fourth fifth sixth seventh eighth'.split(); NUM={'one':1,'two':2}
D='Monday Tuesday Wednesday Thursday Friday Saturday'.split()
def clues(q): return [m for m in re.findall(r'^\d+\. (.+)$',q,re.M)]
def bt(vars_,dom,cons,groups):            # generic backtracking, cons=(vars,fn), all-different inside groups
    sols=[];a={}
    by=C.defaultdict(list)
    for vs,f in cons:
        for v in vs: by[v].append((vs,f))
    order=sorted(vars_,key=lambda v:-len(by[v]))
    def go(i):
        if i==len(order): sols.append(dict(a)); return
        v=order[i]
        for x in dom:
            if any(a.get(u)==x for u in groups[v] if u!=v): continue
            a[v]=x
            if all(f(*(a[u] for u in vs)) for vs,f in by[v] if all(u in a for u in vs)): go(i+1)
            del a[v]
    go(0); return sols
def seating(q):
    ppl=re.search(r'Eight friends, (.+?), sit',q)[1].replace(' and ',', ').split(', '); circ='circular' in q; n=8; c=[]
    for t in clues(q):
        w=[x for x in re.findall(r'[A-Z][a-z]+',t) if x in ppl]
        if m:=re.search(r'sits (immediately|second|third) to the (left|right)',t):
            k=O[m[1]]*(1 if m[2]=='left' else -1)
            # circle, facing centre, seats clockwise: person's left = clockwise. row facing north: left = lower seat
            c.append((w,(lambda a,b,k=k:(a-b)%n==k%n) if circ else (lambda a,b,k=k:a-b==-k)))
        elif 'opposite' in t: c.append((w,lambda a,b:(a-b)%n==4))
        elif 'not an immediate' in t: c.append((w,lambda a,b:(a-b)%n not in(1,n-1)))
        elif 'somewhere' in t: c.append((w,lambda a,b:a<b))
        elif m:=re.search(r'Exactly (\d+) p',t): c.append((w,lambda a,b,k=int(m[1]):abs(a-b)==k+1))
        elif 'does not sit at either' in t: c.append((w,lambda a:a not in(0,7)))
        elif 'one of the two ends' in t: c.append((w,lambda a:a in(0,7)))
        else: raise Exception(t)
    if circ: c.append(([ppl[0]],lambda a:a==0))
    S=bt(ppl,range(n),c,{p:ppl for p in ppl}); out=set()
    for s in S:
        at={v:k for k,v in s.items()}
        if m:=re.search(r'Who sits (\w+) to the (left|right) of (\w+)\?',q): out.add(at[(s[m[3]]+O[m[1]]*(1 if m[2]=='left' else -1))%n])
        else: out.add(at[ORD.index(re.search(r'Who sits (\w+) from the left',q)[1])-1])
    return len(S),out
def ranking(q):
    ppl=re.search(r'Six people, (.+?), are',q)[1].replace(' and ',', ').split(', '); top=re.search(r'from the (\w+) to',q)[1]; c=[]
    for t in clues(q):
        w=[x for x in re.findall(r'[A-Z][a-z]+',t) if x in ppl]
        if m:=re.search(r'exactly (one|two)',t): c.append((w,lambda a,b,k=NUM[m[1]]:b-a==k+1))
        elif 'than' in t: c.append((w,lambda a,b:a<b))
        else: c.append((w,lambda a,z=0 if f'not the {top}.' in t else 5:a!=z))
    S=bt(ppl,range(6),c,{p:ppl for p in ppl}); k=int(re.search(r'position (\d)',q)[1])-1
    return len(S),{next(p for p in s if s[p]==k) for s in S}
def scheduling(q):
    G=[re.search(p,q)[1].replace(' and ',', ').split(', ') for p in (r'Six students, (.+?), each',r'different subject \((.+?)\)',r'different city \((.+?)\)')]
    V=[f'{k}{x}' for k,g in enumerate(G) for x in g]; gr={v:[u for u in V if u[0]==v[0]] for v in V}
    def ents(t):
        r=[]
        for m in re.finditer(r"(\w+)'s exam|exam in (\w+)|[Tt]he (\w+) exam",t):
            r.append('0'+m[1] if m[1] else '2'+m[2] if m[2] else '1'+m[3])
        return r
    c=[]
    for t in clues(q):
        w=ents(t); assert len(w)==2 and all(x in V for x in w),(t,w)
        if 'same day' in t:f=lambda a,b:a==b
        elif 'immediately before' in t:f=lambda a,b:a==b-1
        elif 'earlier' in t:f=lambda a,b:a<b
        else:f=lambda a,b,k=2 if 'one day' in t else 3:abs(a-b)==k
        c.append((w,f))
    S=bt(V,range(6),c,gr); L=q.split('\n')[-1]; e=ents(L.replace("Which subject's exam",'').replace('is the exam that','').replace('Whose exam','')); out=set()
    for s in S:
        d=s[e[-1]]
        if L.startswith('On which'): out.add(D[d])
        else: k={'Whos':'0','Whic':'1','In w':'2'}[L[:4]]; out.add(next(v[1:] for v in V if v[0]==k and s[v]==d))
    return len(S),out
def knights(q):
    p=[m for m in re.findall(r'(\w+) says',q)]; st=re.findall(r'says, "(.+?)\."',q); S=[]
    for w in I.product([0,1],repeat=len(p)):
        W=dict(zip(p,w)); ok=1
        for x,t in zip(p,st):
            n=[y for y in re.findall(r'[A-Z][a-z]+',t) if y in p]
            if 'same type' in t:v=W[n[0]]==W[n[1]]
            elif m:=re.search(r'xactly (\d)',t):v=len(p)-sum(w)==int(m[1])
            elif 'least' in t:v=not(W[n[0]] and W[n[1]])
            elif 'is a liar' in t:v=not W[n[0]]
            else:v=W[n[0]]
            ok&=bool(W[x])==bool(v)
        if ok:S.append(W)
    return len(S),{next(y for y in p if not W[y]) if 'only liar' in q else next(y for y in p if W[y]) for W in S}
def blood(q):
    par=C.defaultdict(set);sp={};sex={}
    for a,k,b in re.findall(r'(\w+) is the (husband|wife|son|daughter|father|mother) of (\w+)\.',q):
        sex[a]='M' if k in('husband','son','father') else 'F'
        if k in('husband','wife'): sp[a]=b;sp[b]=a;sex[b]='F' if k=='husband' else 'M'
        elif k in('son','daughter'): par[a].add(b)
        else: par[b].add(a)
    for k in list(par): par[k]|={sp[x] for x in par[k] if x in sp}
    st={'U':lambda x:par.get(x,set()),'D':lambda x:{k for k in par if x in par[k]},'S':lambda x:{sp[x]} if x in sp else set()}
    R={'S':'husband wife','U':'father mother','D':'son daughter','UD':'brother sister','UU':'grandfather grandmother','DD':'grandson granddaughter','UUD':'uncle aunt','UUDS':'uncle aunt','UDD':'nephew niece','SUDD':'nephew niece','UUDD':'cousin cousin','SU':'father-in-law mother-in-law','DS':'son-in-law daughter-in-law','SUD':'brother-in-law sister-in-law','UDS':'brother-in-law sister-in-law','SUDS':'brother-in-law sister-in-law'}
    a,b=re.search(r'What is (\w+) to (\w+)\?',q).groups(); hit=[]
    for p,w in R.items():
        c={(b,)}
        for m in p: c={t+(y,) for t in c for y in st[m](t[-1]) if y not in t}
        if any(t[-1]==a for t in c): hit.append((len(p),w.split()[sex[a]=='F']))
    lo=min(h[0] for h in hit); o={h[1] for h in hit if h[0]==lo}; return len(o),o
for (sp,f),fn in {('harder','blood'):blood,('harder','seating'):seating,('unseen','ranking'):ranking,('harder','scheduling'):scheduling,('unseen','knights'):knights}.items():
    X=[p for p in P if p['split']==sp and p['family']==f]; ok=0
    for p in X:
        n,a=fn(p['question']); ok+=(n==1 and a=={p['answer']})
        if not(n==1 and a=={p['answer']}): print('MISMATCH',p['id'],n,a,p['answer'])
    print(f,f'{ok}/{len(X)} unique and matching')
