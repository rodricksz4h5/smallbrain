"""Save the text part of Qwen3.5-2B (no vision or MTP weights) as weights/base and prove every tensor is unchanged."""
import glob,hashlib,json,os,sys,torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM,AutoTokenizer
SRC,OUT=sys.argv[1:3];REPO="Qwen/Qwen3.5-2B"
rev=os.path.basename(snapshot_download(REPO,allow_patterns=["config.json"]))
snapshot_download(REPO,revision=rev,local_dir=SRC,allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])
m=AutoModelForCausalLM.from_pretrained(SRC,dtype="auto",low_cpu_mem_usage=True);n=sum(p.numel() for p in m.parameters())
m.save_pretrained(OUT);AutoTokenizer.from_pretrained(SRC).save_pretrained(OUT);del m
def tensors(d):
    for f in sorted(glob.glob(d+"/*.safetensors")):
        with safe_open(f,"pt") as h:
            for k in h.keys():yield k,h.get_tensor(k)
dig=lambda t:(tuple(t.shape),str(t.dtype),hashlib.sha256(t.contiguous().flatten().view(torch.uint8).numpy().tobytes()).hexdigest())
S={};full=0
for k,t in tensors(SRC):full+=t.numel();S.setdefault(dig(t),[]).append(k)
out=0;bad=[];vis=[]
for k,t in tensors(OUT):
    out+=t.numel();src=S.get(dig(t));bad+=[] if src else [k];vis+=[k] if "visual" in k or "mtp" in k else []
r=dict(source=REPO,revision=rev,parameters_in_original_files=full,parameters_loaded=n,parameters_saved=out,changed_tensors=bad,vision_or_mtp_tensors=vis,sha256={os.path.basename(f):hashlib.file_digest(open(f,"rb"),"sha256").hexdigest() for f in sorted(glob.glob(OUT+"/*.safetensors"))})
print(json.dumps(r,indent=1));assert not bad and not vis and n==out<2e9;json.dump(r,open("logs/base_weights.json","w"),indent=1);print("TEXT ONLY OK")
