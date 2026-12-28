import json,urllib.request as u
from concurrent.futures import ThreadPoolExecutor as T
def get(p):
    try: return json.load(u.urlopen(u.Request('https://huggingface.co/api/models'+p,headers={'User-Agent':'python'}),timeout=15))
    except Exception as e: return {'err':str(e)}
known=['Qwen/Qwen3-1.7B','Qwen/Qwen3-1.7B-Base','Qwen/Qwen2.5-1.5B-Instruct','Qwen/Qwen2.5-Math-1.5B-Instruct','deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B','agentica-org/DeepScaleR-1.5B-Preview','nvidia/OpenReasoning-Nemotron-1.5B','LiquidAI/LFM2.5-1.2B-Instruct','LiquidAI/LFM2.5-1.2B-Thinking','WeiboAI/VibeThinker-1.5B','Qwen/Qwen3.5-2B','Qwen/Qwen3.5-0.8B','google/gemma-3-1b-it','HuggingFaceTB/SmolLM2-1.7B-Instruct','tiiuae/Falcon-H1-1.5B-Deep-Instruct','ibm-granite/granite-4.0-1b']
found=[]
for s in ('Qwen3.5','Qwen3.6','Qwen4','gemma-4','LFM2.5','LFM3','SmolLM3','granite-4','MiniCPM5','reasoning-1.5B','reasoning-2B'):
    r=get(f'?search={s}&sort=downloads&direction=-1&limit=12')
    if isinstance(r,list): found+=[x['id'] for x in r if not any(k in x['id'].lower() for k in('gguf','awq','fp8','mlx','int4','int8','gptq','onnx','bnb'))]
ids=list(dict.fromkeys(known+found))
def info(i):
    r=get('/'+i); st=r.get('safetensors') or {}; n=st.get('total')
    return (n or 0,i,(r.get('cardData')or{}).get('license'),(r.get('createdAt')or'')[:10],r.get('gated'),r.get('err'))
with T(8) as ex:
    for x in sorted(ex.map(info,ids),reverse=True):
        if x[0]<2.6e9: print(f'{x[0]/1e9:.3f}B',*x[1:])
