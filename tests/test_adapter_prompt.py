"""solve.py must build exactly the prompt train.py trained on, and load + merge the saved adapter (tiny model, CPU)."""
import os,sys,json,torch
os.environ['SB_PROMPT']='prompts/train.json';sys.path.insert(0,'src')
import train,types
solve=types.ModuleType('solve');_c=open('src/solve.py',encoding='utf-8').read();exec(compile(_c[:_c.index('import argparse')],'solve.py','exec'),solve.__dict__)
from transformers import AutoTokenizer
q='If x + 2 = 5, what is x?';tok=AutoTokenizer.from_pretrained('.cache/tiny/base')
a,b=train.build_prompt(tok,q),solve.prompt(tok,q);print(repr(a));assert a==b,('PROMPTS DIFFER',b)
solve.BASE_MODEL='.cache/tiny/base';solve.DTYPE=torch.float32
base=solve.AutoModelForCausalLM.from_pretrained('.cache/tiny/base').state_dict()
solve.ADAPTER='.cache/tiny/out/adapter';_,m=solve.load_model('cpu');s=m.state_dict()
n=sum(not torch.equal(base[k].float(),s[k].float()) for k in s if k in base);print('tensors',len(s),'changed by adapter',n,'params',solve.n_params(m));assert n>0
print('OK')
