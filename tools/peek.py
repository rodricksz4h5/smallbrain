import json,random,sys,re,collections as C
D='starter_kit/small_brain_big_reasoning_starter_kit/data/'
tr=[json.loads(l) for l in open(D+'train.jsonl',encoding='utf-8')]
fams=sys.argv[1].split(','); k=int(sys.argv[2])
for f in fams:
    s=[x for x in tr if x['family']==f]; L=sorted(len(x['solution']) for x in s)
    print('#####',f,'solution chars median/p95/max',L[len(L)//2],L[int(.95*len(L))],L[-1])
    r=random.Random(3)
    for d in (1,2,3):
        for x in r.sample([y for y in s if y['difficulty']==d],k):
            print(f"[d{d} {x['answer_type']}] {x['question']}\n  SOL: {x['solution']}\n")
