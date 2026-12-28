import json,sys,csv,collections as C
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import score,extract_answer as X
n=C.Counter();S=[]
for l in open('bench/probe.jsonl',encoding='utf-8'):
    r=json.loads(l);k=(r['split'],r['family']);n[k]+=1
    if n[k]<=10:S.append(r)
I={r['id'] for r in S}
for m,f in (('Qwen3-1.7B base','kaggle/dl_177c9/bakeoff/Qwen3-1.7B/generations.jsonl'),('Qwen3.5-2B base','kaggle/dl_6a60e/bakeoff/Qwen3.5-2B/generations.jsonl')):
    p={};cap=no=0
    for l in open(f,encoding='utf-8'):
        g=json.loads(l)
        if g['id'] in I:
            try:p[g['id']]=X(g['text'])
            except IndexError:p[g['id']]=''
            cap+=g['n_tokens']>=1024;no+='ANSWER:' not in g['text'].upper()
    o,s,_=score(p,S);print(m,round(o,4),{k:round(v,3) for k,v in s.items()},'cap',cap,'noANSWER',no)
