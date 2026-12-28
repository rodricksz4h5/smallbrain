"""CPU copies of the training script before/after the memory change, for a loss comparison."""
for src,out in (('src/train.py','new'),('.cache/train_before.py','old')):
    s=open(src,encoding='utf-8').read()
    for a,b in [('device_map={"": 0}','device_map={"": "cpu"}'),('dtype = torch.bfloat16 if args.bf16 else torch.float16','dtype = torch.float32'),('fp16=not args.bf16','use_cpu=True, fp16=False'),('gpu=torch.cuda.get_device_name(0)','gpu="cpu"'),('logging_steps=25','logging_steps=1')]:
        assert s.count(a)==1,(src,a,s.count(a));s=s.replace(a,b)
    open(f'.cache/tiny/{out}_cpu.py','w',encoding='utf-8').write(s)
