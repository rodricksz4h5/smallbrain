import json,sys,re,collections as C
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import normalize_answer as N,extract_answer as X
L={}
for l in open('bench/probe.jsonl',encoding='utf-8'): r=json.loads(l);L[r['id']]=r
def ext(t):
    try:return X(t)
    except IndexError:return ''
for m,f in (('Qwen3-1.7B','kaggle/dl_177c9/bakeoff/Qwen3-1.7B/generations.jsonl'),('Qwen3.5-2B','kaggle/dl_6a60e/bakeoff/Qwen3.5-2B/generations.jsonl')):
    G=[json.loads(l) for l in open(f,encoding='utf-8')]; st=C.Counter();sp=C.defaultdict(C.Counter);ex=C.defaultdict(list)
    for g in G:
        r=L[g['id']];a=ext(g['text']);ok=bool(a) and N(a,r['answer_type'])==N(r['answer'],r['answer_type'])
        has='ANSWER' in g['text'].upper(); cap=g['n_tokens']>=1024
        k='correct' if ok else 'wrong answer' if a and N(a,r['answer_type']) else 'bad format' if a else 'cut at 1024' if cap else 'stopped early, no ANSWER'
        # lenient: gold value is the last thing stated although the ANSWER line is missing/badly formatted
        if k in('bad format','stopped early, no ANSWER'):
            tail=g['text'].strip().splitlines()[-1] if g['text'].strip() else ''
            if re.search(r'(?<![\w.])'+re.escape(r['answer'])+r'(?![\w])',tail,re.I): st['  of which right value, wrong format']+=1
        st[k]+=1; sp[r['split']][k]+=1; ex[k].append(g)
    print('=====',m); print(dict(st))
    for s,c in sp.items():
        fin=c['correct']+c['wrong answer']+c['bad format']; print(f'  {s}: {dict(c)} | accuracy when it finishes {c["correct"]/max(1,fin):.2f}')
    for k in ('stopped early, no ANSWER','bad format','cut at 1024'):
        for g in ex[k][:2]: print(f'\n--[{k}] {L[g["id"]]["family"]} gold={L[g["id"]]["answer"]} tok={g["n_tokens"]}\n   ...',g['text'][-450:].replace('\n','\n   '))
