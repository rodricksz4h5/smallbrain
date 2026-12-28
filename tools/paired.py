import json,sys,collections as C
sys.path.insert(0,'starter_kit/small_brain_big_reasoning_starter_kit')
from evaluate import normalize_answer as N,extract_answer as X
L={(r:=json.loads(l))['id']:r for l in open('bench/probe.jsonl',encoding='utf-8')}
def res(f):
    o={}
    for l in open(f,encoding='utf-8'):
        g=json.loads(l);r=L[g['id']]
        try:a=N(X(g['text']),r['answer_type'])
        except IndexError:a=''
        o[g['id']]=(bool(a),a!='' and a==N(r['answer'],r['answer_type']),g['n_tokens'])
    return o
A=res('kaggle/dl_177c9/bakeoff/Qwen3-1.7B/generations.jsonl');B=res('kaggle/dl_6a60e/bakeoff/Qwen3.5-2B/generations.jsonl')
for s in ('seen','harder','unseen'):
    I=[i for i in L if L[i]['split']==s and A[i][0] and B[i][0]]
    a,b=sum(A[i][1] for i in I),sum(B[i][1] for i in I)
    print(s,'both answered',len(I),f'| Qwen3-1.7B {a/len(I):.2f} | Qwen3.5-2B {b/len(I):.2f} | only-3 right {sum(A[i][1] and not B[i][1] for i in I)} only-3.5 right {sum(B[i][1] and not A[i][1] for i in I)}')
print('solved by either', {s:round(sum(A[i][1] or B[i][1] for i in L if L[i]['split']==s)/sum(L[i]['split']==s for i in L),3) for s in ('seen','harder','unseen')})
for t in ('ANSWER: ','ANSWER:  \n','ANSWER:'):
    try: print(repr(t),'->',repr(X(t)))
    except Exception as e: print(repr(t),'-> evaluate.py CRASH',repr(e))
