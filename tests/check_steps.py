"""Every 'x op y = z' written in coding/calendar solutions must be true, and the coding answer is re-derived from the examples."""
import json,re,collections as C
A='ABCDEFGHIJKLMNOPQRSTUVWXYZ';R=[json.loads(l) for l in open('data_gen/hard.jsonl',encoding='utf-8')];bad=C.Counter();n=C.Counter();amb=C.Counter()
for x in R:
    f=x['family']
    if f not in('coding','calendar'):continue
    s=x['solution']
    for a,o,b,c in re.findall(r'(?<![\d+=x] )(?<![\d+-])(-?\d+) ?([+-]) ?(\d+) ?= ?(-?\d+)',s):
        n[f]+=1;bad[f]+=(int(a)+int(b) if o=='+' else int(a)-int(b))!=int(c)
    if f=='coding':
        for a,b in re.findall(r'\b([A-Z])=(\d+)',s):n[f]+=1;bad[f]+=A.index(a)+1!=int(b)
        q=x['question'];E=re.findall(r'([A-Z]{4,}) is written as ([A-Z]+)',q);t=re.search(r'code for ([A-Z]+)\?',q)[1];S=set()
        def enc(w,o,r,a,b):
            v=[A.index(c) for c in w];v=[25-i for i in v] if o else v;v=v[::-1] if r else v;return ''.join(A[(i+a+b*k)%26] for k,i in enumerate(v))
        for o in(0,1):
            for r in(0,1):
                for a in range(26):
                    for b in range(26):
                        if enc(E[0][0],o,r,a,b)==E[0][1] and enc(E[1][0],o,r,a,b)==E[1][1]:S.add(enc(t,o,r,a,b))
        amb['ok' if S=={x['answer']} else 'WRONG']+=1
print('statements checked',dict(n),'false',dict(bad),'| coding answers',dict(amb))
s=C.Counter()
for x in R:
    if x['family'] in('coding','calendar') and s[x['family']]<2:s[x['family']]+=1;print('\n##',x['question'][-330:],'\n>>',x['solution'])
print({f:max(len(x['solution']) for x in R if x['family']==f) for f in('coding','calendar')})
