"""submission/solve.py: patched template with the prompt baked in (no environment switches, no extra files)."""
import json,os,re,sys
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); s=open(f"{R}/src/solve.py",encoding="utf-8").read()
p=json.load(open(f"{R}/prompts/{sys.argv[1]}.json",encoding="utf-8"))
i=s.index('SYSTEM = ("You are'); j=s.index('# Same rule as the official scorer')
s=s[:i]+"SYSTEM = "+json.dumps(p["system"],ensure_ascii=False)+"\n# Worked examples from the provided train.jsonl, shown to the model before every puzzle\nSHOTS = "+json.dumps(p["shots"],ensure_ascii=False,indent=1)+"\nDTYPE = torch.float16\n"+s[j:]
s=s.replace("rows = [json.loads(l) for l in open(input_path) if l.strip()]",'rows = [json.loads(l) for l in open(input_path, encoding="utf-8-sig") if l.strip()]')
s=s.replace('open(output_path, "w", newline="")','open(output_path, "w", newline="", encoding="utf-8")').replace('"generations.jsonl"), "w") as f','"generations.jsonl"), "w", encoding="utf-8") as f')
assert "os.environ.get(\"SB_" not in s and s.count('encoding="utf-8')>=3
open(f"{R}/submission/{sys.argv[2] if len(sys.argv)>2 else 'solve.py'}","w",encoding="utf-8",newline="\n").write(s); compile(s,"solve","exec"); print("ok",len(s))
