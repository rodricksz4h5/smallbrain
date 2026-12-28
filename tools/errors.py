"""errors.py RUN... : per split accuracy, empties, accuracy when answered, tokens; and which families run out of tokens."""
import json,sys,collections as C
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import normalize_answer as N,extract_answer as X
P={x['id']:x for x in map(json.loads,open('bench/probe.jsonl',encoding='utf-8'))}
for d in sys.argv[1:]:
    G=[json.loads(l) for l in open(d+'/generations.jsonl',encoding='utf-8')];S=C.defaultdict(lambda:[0,0,0,0]);cap=C.Counter()
    for g in G:
        p=P[g['id']];m=g['text'].upper().rfind('ANSWER:');a=(g['text'][m+7:].strip().splitlines() or [''])[0] if m>=0 else '';s=S[p['split']];s[0]+=1;s[1]+=bool(a.strip());s[3]+=g['n_tokens']
        try:s[2]+=bool(a.strip()) and N(a,p['answer_type'])==N(p['answer'],p['answer_type'])
        except Exception:pass
        cap[p['split'][:2]+':'+p['family']]+=g['n_tokens']>=1020
    print(d);[print(f'  {k:7} acc {v[2]/v[0]:.3f} answered {v[1]/v[0]:.2f} acc-if-answered {v[2]/max(1,v[1]):.3f} tokens {v[3]/v[0]:.0f}') for k,v in S.items()];print('  out of tokens:',sum(cap.values()),cap.most_common(14))
