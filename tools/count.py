import json,struct,urllib.request as u,collections as C,math
def rng(url,a,b): return u.urlopen(u.Request(url,headers={'Range':f'bytes={a}-{b}','User-Agent':'python'}),timeout=25).read()
for m in ('Qwen/Qwen3.5-2B','openbmb/MiniCPM5-2B','LiquidAI/LFM3-1.7B','Qwen/Qwen3-1.7B'):
    try:
        api=json.load(u.urlopen(f'https://huggingface.co/api/models/{m}',timeout=20)); files=[s['rfilename'] for s in api['siblings']]
        cfg=json.load(u.urlopen(f'https://huggingface.co/{m}/raw/main/config.json',timeout=20))
        t=cfg.get('text_config',cfg); print('==',m,cfg.get('architectures'),'tied',cfg.get('tie_word_embeddings'),t.get('tie_word_embeddings'),'vocab',t.get('vocab_size'),'layers',t.get('num_hidden_layers'),'lic',api['cardData'].get('license_name'),api['cardData'].get('license_link'))
        c=C.Counter()
        for f in files:
            if f.endswith('.safetensors') and '/' not in f:
                url=f'https://huggingface.co/{m}/resolve/main/{f}'; n=struct.unpack('<Q',rng(url,0,7))[0]
                for k,v in json.loads(rng(url,8,7+n)).items():
                    if k!='__metadata__': c['.'.join(k.split('.')[:2 if 'layers' not in k.split('.')[:2] else 1])]+=math.prod(v['shape'])
        print({k:round(v/1e9,4) for k,v in c.items()},'total %.4fB'%(sum(c.values())/1e9))
    except Exception as e: print(m,'ERR',e)
for m in ('Qwen/Qwen3.5-2B','LiquidAI/LFM3-1.7B'):
    r=u.urlopen(f'https://huggingface.co/{m}/raw/main/README.md',timeout=20).read().decode(); print('\n######',m,len(r)); print(r[:5500])
