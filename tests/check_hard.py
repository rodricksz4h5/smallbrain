"""Re-solve hard training puzzles from their text with separate code; check format, length and overlap with the probe."""
import json,re,sys,itertools as I,collections as C,importlib.util as U,datetime as dt
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import normalize_answer as N,extract_answer as X
R=[json.loads(l) for l in open('data_gen/hard.jsonl',encoding='utf-8')]
P={json.loads(l)['question'] for l in open('bench/probe.jsonl',encoding='utf-8')}
print(len(R),C.Counter(x['family'] for x in R),'in probe:',sum(x['question'] in P for x in R),'answer-line mismatches:',sum(N(X(x['solution']),x['answer_type'])!=N(x['answer'],x['answer_type']) or not N(x['answer'],x['answer_type']) for x in R))
O={'immediately':1,'first':1,'second':2,'third':3,'fourth':4,'fifth':5,'sixth':6,'seventh':7,'eighth':8,'ninth':9}
def search(vs,dom,cons,grp):
    by=C.defaultdict(list);[by[v].append((w,f)) for w,f in cons for v in w];order=sorted(vs,key=lambda v:-len(by[v]));a={};S=[]
    def go(i):
        if len(S)>1:return
        if i==len(order):S.append(dict(a));return
        v=order[i]
        for x in dom:
            if any(a.get(u)==x for u in grp[v] if u!=v):continue
            a[v]=x
            if all(f(*(a[u] for u in w)) for w,f in by[v] if all(u in a for u in w)):go(i+1)
            del a[v]
    go(0);return S
def seating(q):
    n=int(q.split()[0]);p=re.search(r'(?:friends|people), (.+?), sit',q)[1].replace(' and ',', ').split(', ');circ='circular' in q;c=[]
    for t in re.findall(r'^\d+\. (.+)$',q,re.M):
        w=[x for x in re.findall(r'[A-Z][a-z]+',t) if x in p]
        if m:=re.search(r'(immediately|second|third) to the (left|right)',t):
            k=O[m[1]]*(1 if m[2]=='left' else -1);f=(lambda a,b,k=k:(a-b-k)%n==0) if circ else (lambda a,b,k=k:b-a==k)
        elif 'do not sit next' in t:f=lambda a,b:(a-b)%n not in(1,n-1)
        elif 'next to each' in t:f=lambda a,b:(a-b)%n in(1,n-1)
        elif 'neighbours' in t:f=lambda a,b:abs(a-b)==1
        elif 'exactly one person' in t:f=lambda a,b:abs(a-b)==2
        elif m:=re.search(r'exactly (\d) people',t):f=lambda a,b,k=int(m[1]):abs(a-b)==k+1
        elif 'somewhere' in t:f=lambda a,b:a<b
        elif 'ends' in t:f=lambda a:a in(0,n-1)
        elif m:=re.search(r'sits (\w+) from the left end',t):f=lambda a,k=O[m[1]]-1:a==k
        else:raise Exception(t)
        c.append((w,f))
    if circ:c.append(([p[0]],lambda a:a==0))
    S=search(p,range(n),c,{v:p for v in p})
    if len(S)!=1:return None
    s=S[0];at={v:k for k,v in s.items()}
    if circ:m=re.search(r'Who sits (\w+) to the (left|right) of (\w+)\?',q);return at[(s[m[3]]+O[m[1]]*(1 if m[2]=='left' else -1))%n]
    m=re.search(r'Who sits (\w+) from the (left|right) end\?',q);k=O[m[1]];return at[k-1 if m[2]=='left' else n-k]
D='Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split()
def scheduling(q):
    n=int(q.split()[0]);G=[re.search(p,q)[1].replace(' and ',', ').split(', ') for p in(r'speakers, (.+?), each',r'different subject: (.+?)\.')]+([re.search(r'different city: (.+?)\.',q)[1].replace(' and ',', ').split(', ')] if 'different city' in q else [])
    V=[f'{i}{x}' for i,g in enumerate(G) for x in g];gr={v:[u for u in V if u[0]==v[0]] for v in V}
    def E(t):return ['0'+m[1] if m[1] else '2'+m[2] if m[2] else '1'+m[3] for m in re.finditer(r"(\w+)'s talk|talk in (\w+)|[Tt]he (\w+) talk",t)]
    c=[]
    for t in re.findall(r'^\d+\. (.+)$',q,re.M):
        w=E(t);d=[D.index(x) for x in D if re.search(rf'on {x}',t)]
        if 'is not on' in t:f=lambda a,k=d[0]:a!=k
        elif d:f=lambda a,k=d[0]:a==k
        elif 'same day' in t:f=lambda a,b:a==b
        elif 'immediately before' in t:f=lambda a,b:b-a==1
        elif 'immediately after' in t:f=lambda a,b:a-b==1
        elif 'earlier' in t:f=lambda a,b:a<b
        else:f=lambda a,b,k=2 if 'one day' in t else 3:abs(a-b)==k
        assert all(x in V for x in w) and len(w)==(1 if d else 2),(t,w);c.append((w,f))
    S=search(V,range(n),c,gr)
    if len(S)!=1:return None
    s=S[0];l=q.split('\n')[-1];e=E(l.replace("Which subject's talk",'').replace('is the talk that','').replace('Whose talk',''))[-1]
    if l.startswith('On which'):return D[s[e]]
    k={'Whos':'0','Whic':'1','In w':'2'}[l[:4]];return next(v[1:] for v in V if v[0]==k and s[v]==s[e])
def direction(q):
    pos={};d={};H=[(0,1),(1,0),(0,-1),(-1,0)];W=['North','East','South','West']
    for w,t,k,c in re.findall(r'(\w+)(?: turns (\w+) and)? walks (\d+) km(?: towards the (\w+))?',q):
        if c:d[w]=W.index(c);pos[w]=(0,0)
        else:d[w]=(d[w]+{'left':3,'right':1,'around':2}[t])%4
        pos[w]=tuple(a+b*int(k) for a,b in zip(pos[w],H[d[w]]))
    v=list(pos.values());x,y=v[0] if len(v)==1 else (v[0][0]-v[1][0],v[0][1]-v[1][1])
    if 'distance' in q:return str(round((x*x+y*y)**.5))
    return '-'.join(z for z in('North'*(y>0)+'South'*(y<0),'East'*(x>0)+'West'*(x<0)) if z)
def calendar(q):
    if 'clock' in q:
        g,h,e=int(re.search(r'(\d+) minutes',q)[1]),int(re.search(r'at (\d+):00',q)[1]),int(re.search(r'after (\d+) true',q)[1]);t=dt.datetime(2020,1,1,h)+dt.timedelta(minutes=e*(60+(g if 'gains' in q else -g)));return t.strftime('%H:%M')
    m=re.search(r'is (\d+ \w+ \d+)\?',q)[1];return D[dt.datetime.strptime(m,'%d %B %Y').weekday()]
for f in(seating,scheduling,direction,calendar):
    X_=[x for x in R if x['family']==f.__name__][:400];b=[x for x in X_ if f(x['question'])!=x['answer']];print(f.__name__,f'{len(X_)-len(b)}/{len(X_)} match',(b[0]['question'],b[0]['answer'],f(b[0]['question'])) if b else '')
