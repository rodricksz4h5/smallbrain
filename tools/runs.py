import json,sys,glob,os,re,collections as C
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import score,extract_answer as X,normalize_answer as N
L={(r:=json.loads(l))['id']:r for l in open('bench/probe.jsonl',encoding='utf-8')}
def x(t):
    try:return X(t)
    except IndexError:return ''
F=sorted(set(glob.glob('kaggle/o2_*/exp02/*/generations.jsonl'))); garb={}
print(f"{'run':38s} score  seen  hard  uns | cap early-noANS | tok | acc when answered")
for f in F:
    G=[json.loads(l) for l in open(f,encoding='utf-8')]; n=os.path.basename(os.path.dirname(f)); S=[L[g['id']] for g in G]
    p={g['id']:x(g['text']) for g in G}; o,s,_=score(p,S); an=[r for r in S if N(p[r['id']],r['answer_type'])]
    ok=sum(N(p[r['id']],r['answer_type'])==N(r['answer'],r['answer_type']) for r in an)
    early=[g for g in G if g['n_tokens']<1024 and 'ANSWER:' not in g['text'].upper()]
    print(f"{n:38s} {o:.3f} {s['seen']:.3f} {s['harder']:.3f} {s['unseen']:.3f} | {sum(g['n_tokens']>=1024 for g in G):3d} {len(early):3d} | {sum(g['n_tokens'] for g in G)/len(G):.0f} | {ok/len(an):.2f} of {len(an)}")
    garb[n]=[(L[g['id']]['family'],L[g['id']]['answer'],g['text'].strip()[-70:]) for g in early]
for n in garb:
    if '3.5' in n:
        print('\n',n); [print('   ',a) for a in garb[n][:9]]
