import os,torch
from transformers import AutoConfig,AutoModelForCausalLM
from huggingface_hub import snapshot_download
d='.cache/tiny35/base';os.makedirs(d,exist_ok=True)
snapshot_download('Qwen/Qwen3.5-2B',local_dir=d,allow_patterns=['*.json','*.txt','*.jinja'],ignore_patterns=['*index*'])
c=AutoConfig.from_pretrained(d);t=getattr(c,'text_config',c);print(type(t).__name__,t.num_hidden_layers,t.layer_types[:5])
t.hidden_size=64;t.intermediate_size=128;t.num_hidden_layers=4;t.layer_types=t.layer_types[:4];t.num_attention_heads=2;t.num_key_value_heads=2;t.head_dim=32
for k in('linear_num_key_heads','linear_num_value_heads'):
    if hasattr(t,k):setattr(t,k,2)
for k in('linear_key_head_dim','linear_value_head_dim'):
    if hasattr(t,k):setattr(t,k,32)
m=AutoModelForCausalLM.from_config(t);print(type(m).__name__);m.save_pretrained(d);print('ok')
