"""Mix teacher solutions and gold solutions into one SFT file.  build_sft.py TEACHER_GLOB TRAIN_JSONL OUT [gold_per_family] [cap_per_type] [hard_per_family] [gold_min_difficulty]
TEACHER_GLOB may be several globs joined by commas."""
import sys,json,glob,random,collections as C
g,tr,out=sys.argv[1:4];gold=int(sys.argv[4]) if len(sys.argv)>4 else 500;cap=int(sys.argv[5]) if len(sys.argv)>5 else 500
r=random.Random(0);P=C.defaultdict(list)
for f in sorted(p for q in g.split(',') for p in glob.glob(q)):
    for l in open(f,encoding='utf-8'):
        x=json.loads(l)
        if x['text'].upper().count('ANSWER:')==1 and x['n_tokens']<=700:P[x['family'],x['question']].append(x)
F=C.defaultdict(list)
for (f,q),v in P.items():x=min(v,key=lambda y:y['n_tokens']);F[f].append(dict(question=q,solution=x['text'].strip(),family=f,src='teacher'))
rows=[]
for f,v in F.items():r.shuffle(v);rows+=v[:cap]
md=int(sys.argv[7]) if len(sys.argv)>7 else 0;G=C.defaultdict(list);used={x['question'] for x in rows}
for l in open(tr,encoding='utf-8'):
    x=json.loads(l)
    if x['question'] not in used and x.get('difficulty',9)>=md:G[x['family']].append(x)
for f,v in G.items():r.shuffle(v);rows+=[dict(question=x['question'],solution=x['solution'],family=f,src='gold') for x in v[:gold]]
PR={json.loads(l)['question'] for l in open('bench/probe.jsonl',encoding='utf-8')}      # never train on a test question
H=C.defaultdict(list)
for f in ('data_gen/hard.jsonl','data_gen/hard2.jsonl'):
    for l in open(f,encoding='utf-8'):x=json.loads(l);H[x['family']].append(x)
hard=int(sys.argv[6]) if len(sys.argv)>6 else 400
for f,v in H.items():r.shuffle(v);rows+=[dict(question=x['question'],solution=x['solution'],family=f,src='hard') for x in v[:hard]]
n0=len(rows);rows=[x for x in rows if x['question'] not in PR];print('removed (in probe):',n0-len(rows))
if len(sys.argv)>7:rows=[x for x in rows if x['solution'].count('ANSWER:')==1 and x['solution'].strip().split('\n')[-1].startswith('ANSWER:')]      # from round 3 on
r.shuffle(rows);S=set();rows=[x for x in rows if not(x['question'] in S or S.add(x['question']))]      # keep the first copy of a repeated question
with open(out,'w',encoding='utf-8',newline='\n') as h:
    for x in rows:h.write(json.dumps(x,ensure_ascii=False)+'\n')
print(len(rows),C.Counter(x['src'] for x in rows));print(C.Counter(x['family'] for x in rows if x['src']=='teacher'))
