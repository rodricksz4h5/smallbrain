import json,re,collections as C
D='starter_kit/small_brain_big_reasoning_starter_kit/data/'
R=lambda f:[json.loads(l) for l in open(D+f,encoding='utf-8')]
tr,dv,un=R('train.jsonl'),R('dev.jsonl'),R('dev_unlabeled.jsonl')
names=C.Counter(w for x in tr for w in set(re.findall(r'\b[A-Z][a-z]+\b',x['question'])))
def g(q,n=5):
    w=re.sub(r'\d+','#',re.sub(r'\b[A-Z][a-z]+\b','N',q)).split(); return {' '.join(w[i:i+n]) for i in range(len(w)-n+1)}
S=set().union(*(g(x['question']) for x in tr))
for n,d in(('dev',dv),('unlabeled',un)):
    nov=[(len(g(x['question'])-S)/max(1,len(g(x['question']))),x['question']) for x in d]
    print(n,'mean novel 5-grams %.3f'%(sum(a for a,_ in nov)/len(nov)),'>30%% novel: %d'%sum(a>.3 for a,_ in nov),'mean chars',sum(len(x['question']) for x in d)//len(d))
    for a,q in sorted(nov,reverse=True)[:6]: print('  %.2f'%a,q[:350].replace('\n',' '))
    new=C.Counter(w for x in d for w in set(re.findall(r'\b[A-Z][a-z]+\b',x['question'])) if w not in names); print('  capitalised words not in train:',new.most_common(20))
