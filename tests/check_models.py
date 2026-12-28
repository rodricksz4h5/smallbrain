"""How do the candidates load through AutoModelForCausalLM (what solve.py does)? Meta device: config only, no weights."""
import torch,transformers,inspect
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
print(transformers.__version__)
for m in ('Qwen/Qwen3.5-2B','Qwen/Qwen3-1.7B','LiquidAI/LFM3-1.7B','Qwen/Qwen2.5-1.5B-Instruct'):
    try:
        c=AutoConfig.from_pretrained(m)
        with torch.device('meta'): x=AutoModelForCausalLM.from_config(c)
        x.tie_weights(); n=sum(p.numel() for p in x.parameters())
        t=AutoTokenizer.from_pretrained(m)
        p=t.apply_chat_template([{'role':'system','content':'S'},{'role':'user','content':'Q'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        print(m,type(x).__name__,f'{n/1e9:.4f}B','pad',t.pad_token,'| prompt:',repr(p))
    except Exception as e: print(m,'ERR',repr(e)[:400])
