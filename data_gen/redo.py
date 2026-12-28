"""Regenerate chosen families of hard.jsonl, keep the rest."""
import json,sys
sys.path.insert(0,'data_gen');import hard
F=sys.argv[2:];n=int(sys.argv[1]);R=[l for l in open('data_gen/hard.jsonl',encoding='utf-8') if json.loads(l)['family'] not in F]
N=[json.dumps(x,ensure_ascii=False)+'\n' for f in F for x in hard.job((f,n,'v2'))]
open('data_gen/hard.jsonl','w',encoding='utf-8',newline='\n').writelines(R+N);print(len(R),'kept',len(N),'new')
