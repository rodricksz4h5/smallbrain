"""Real load + generate + final-answer call with a tiny Qwen3.5 and adapter, on the organisers' library versions (CPU)."""
import torch
c=open('submission/older/solve_ft_vote.py',encoding='utf-8').read();ns={'__name__':'x'};exec(compile(c[:c.index('import argparse')],'s','exec'),ns)
ns['BASE_MODEL']='.cache/tiny35/base';ns['ADAPTER']='.cache/tiny35/adapter_rand';ns['DTYPE']=torch.float32;ns['MAX_NEW_TOKENS']=24
tok,m=ns['load_model']('cpu');print(type(m).__name__,ns['n_params'](m))
q=['What is 2+2?','A longer puzzle about five people in a row. Who is first?']
for s in(0,1):t,n=ns['generate'](tok,m,q,s);print('sample',s,n)
print('finish',ns['finish'](tok,m,q,t)[1],'OK')
