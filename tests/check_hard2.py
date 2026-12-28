import json,re,sys,collections as C
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import normalize_answer as N,extract_answer as X
R=[json.loads(l) for l in open('data_gen/hard2.jsonl',encoding='utf-8')]
print('answer-line mismatch',sum(N(X(x['solution']),x['answer_type'])!=N(x['answer'],x['answer_type']) for x in R))
bad=wrong=0
PATH={'S':'husband wife','U':'father mother','D':'son daughter','UD':'brother sister','UU':'grandfather grandmother','DD':'grandson granddaughter','UUD':'uncle aunt','UUDS':'uncle aunt','UDD':'nephew niece','SUDD':'nephew niece','UUDD':'cousin','SU':'father-in-law mother-in-law','DS':'son-in-law daughter-in-law','SUD':'brother-in-law sister-in-law','UDS':'brother-in-law sister-in-law','SUDS':'brother-in-law sister-in-law'}
for x in R:
    if x['family']!='blood':continue
    q=x['question'];S=re.findall(r"(\w+) is the ([\w-]+) of (\w+)\.",q)+[(a,k,b) for a,b,k in re.findall(r"(\w+) is (\w+)'s ([\w-]+)\.",q)]
    # rebuild the family from the stated facts only (placeholders for unnamed parents), then search the relation again
    par=C.defaultdict(set);sp={};sib=[]
    for a,k,b in S:
        if k in('husband','wife'):sp[a]=b;sp[b]=a
        elif k in('son','daughter'):par[a].add(b)
        elif k in('father','mother'):par[b].add(a)
        elif k in('brother','sister'):sib.append((a,b))
    for _ in range(6):
        for a,b in sib:
            u=par[a]|par[b] or {f'?{a}{b}'};par[a]|=u;par[b]|=u
        for k in list(par):par[k]|={sp[p] for p in par[k] if p in sp}
        for k in list(par):
            v=sorted(par[k])
            if len(v)==2:sp[v[0]]=v[1];sp[v[1]]=v[0]
    ch=re.search(r'links: (.+?)\. ',x['solution'])[1].split(' - ');L={frozenset((a,b)) for a,_,b in S};bad+=any(frozenset(e) not in L for e in zip(ch,ch[1:]))
    st={'U':lambda v:par.get(v,set()),'D':lambda v:{k for k in par if v in par[k]},'S':lambda v:{sp[v]} if v in sp else set()}
    a,b=re.search(r'What is (\w+) to (\w+)\?',q).groups();hit=[]
    for p,w in PATH.items():
        T=[(b,)]
        for m in p:T=[t+(y,) for t in T for y in st[m](t[-1]) if y not in t]
        if any(t[-1]==a for t in T):hit.append((len(p),w))
    wrong+=not hit or x['answer'] not in min(hit)[1].split()
print('blood: chains using an unstated link',bad,'| relation re-derived from text differs',wrong)
s=C.Counter()
for x in R:
    if s[x['family']]<(1 if x['family']=='blood' else 4):s[x['family']]+=1;print('\n##',x['question'],'\n>>',x['solution'])
