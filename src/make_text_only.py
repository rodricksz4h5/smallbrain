"""Copy the text part of Qwen3.5-2B (no vision or MTP weights) to weights/base, byte for byte, then prove it loads identically (float16, as solve.py does)."""
import gc,glob,hashlib,json,os,sys,torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
SRC,OUT=sys.argv[1:3];REPO="Qwen/Qwen3.5-2B"
rev=os.path.basename(snapshot_download(REPO,allow_patterns=["config.json"]))
snapshot_download(REPO,revision=rev,local_dir=SRC,allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])
os.makedirs(OUT,exist_ok=True);T={};full=0
for f in sorted(glob.glob(SRC+"/*.safetensors")):
    with safe_open(f,"pt") as h:
        for k in h.keys():
            t=h.get_tensor(k);full+=t.numel()
            if ".visual." not in k and not k.startswith(("visual","mtp")) and ".mtp" not in k:T[k]=t
saved=sum(t.numel() for t in T.values());save_file(T,OUT+"/model.safetensors",metadata={"format":"pt"});print("dropped",full-saved,"kept",saved,flush=True);del T;gc.collect()
c=AutoConfig.from_pretrained(SRC);c=getattr(c,"text_config",c);c.architectures=["Qwen3_5ForCausalLM"];c.save_pretrained(OUT);AutoTokenizer.from_pretrained(SRC).save_pretrained(OUT)
def load(d):
    m,i=AutoModelForCausalLM.from_pretrained(d,dtype=torch.float16,low_cpu_mem_usage=True,output_loading_info=True);assert not i["missing_keys"],i["missing_keys"]
    n=sum(p.numel() for p in m.parameters());h={k:hashlib.sha256(v.contiguous().flatten().view(torch.uint8).numpy().tobytes()).hexdigest() for k,v in m.state_dict().items()};del m;gc.collect();return n,h
a,b=load(SRC),load(OUT);diff=[k for k in a[1].keys()|b[1].keys() if a[1].get(k)!=b[1].get(k)]
r=dict(source=REPO,revision=rev,parameters_in_original_files=full,parameters_saved=saved,parameters_at_inference=b[0],tensors_compared=len(b[1]),tensors_different=diff,sha256={"model.safetensors":hashlib.file_digest(open(OUT+"/model.safetensors","rb"),"sha256").hexdigest()})
print(json.dumps(r,indent=1));assert not diff and a[0]==b[0]==saved<2e9;json.dump(r,open("logs/base_weights.json","w"),indent=1);print("TEXT ONLY OK")
