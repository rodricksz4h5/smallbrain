"""Teacher solutions with vLLM; only answer-verified ones are kept.  teacher.py ROOT OUT GPU BUDGET_S MODEL
Round 3 version (made from teacher.py): adds the 20 types of families2.py.
Pool = 8 public families (train.jsonl) + our 19 types + reasoning-gym (Apache-2.0). Types close to the probe's unseen types are excluded."""
import os,sys,json,random,time,re,collections as C
R,O,G,B,M=sys.argv[1:6]; G=int(G);B=float(B)
os.environ["CUDA_VISIBLE_DEVICES"]=str(G)
sys.path[:0]=[f"{R}/data_gen",f"{R}/kit"]
from evaluate import normalize_answer as N,extract_answer as X
from families import FAMILIES
from families2 import FAMILIES as NEW
HINT={"name":"Answer with just the name.","integer":"Answer with just the integer.","decimal":"Answer with just the number, rounded to 2 decimal places if needed.","word":"Answer with just the word.","sequence":"Answer with just the term, no spaces.","time":"Answer in 24-hour HH:MM format."}
SYS=("You are an expert at logic and aptitude puzzles. Solve the puzzle with brief working: short lines, only the deductions that matter. Do not restate the puzzle, do not use headings, do not re-check or start over. "
     "Use at most about 250 words. The last line must be exactly 'ANSWER: <answer>' with only the answer after the colon.")
def main():
    global T,RGD,r
    r=random.Random(3000+G); T=C.defaultdict(list)
    for l in open(f"{R}/kit/data/train.jsonl",encoding="utf-8"):
        x=json.loads(l);T[x["family"]].append(x)
    for f in T: T[f]=T[f][G::2]                       # each GPU gets different public puzzles
    for v in T.values(): r.shuffle(v)
    seen=set()
    RGD=C.defaultdict(list)
    if os.path.exists(f"{R}/data_gen/rg_pool.jsonl"):          # made by data_gen/rg_pool.py; each GPU takes every other puzzle
        for i,l in enumerate(open(f"{R}/data_gen/rg_pool.jsonl",encoding="utf-8")):
            if i%2==G:x=json.loads(l);RGD[x["family"]].append((x["question"],x["answer"],x["answer_type"]))
    print("reasoning-gym types:",len(RGD),flush=True)
    def batch(k):
        P=[]
        for f in T:                                   # public families: harder levels favoured
            for _ in range(3*k):
                if T[f]:x=T[f].pop();P.append((f,x["question"],x["answer"],x["answer_type"],"public"))
        for F_,m in ((NEW,4),(FAMILIES,1)):          # round 3: mostly the new types; a question is never repeated
            for f,g in F_.items():
                for _ in range(m*k):
                    for _ in range(5):
                        q,a,t=g(r)
                        if q not in seen:seen.add(q);P.append((f,q+" "+HINT[t],str(a),t,"own"));break
        for f,it in RGD.items():
            for _ in range(k):
                if it:
                    q,a,t=it.pop();P.append((f,q,a,t,"rg"))
        return P
    from vllm import LLM,SamplingParams
    llm=LLM(M,dtype="float16",max_model_len=2560,gpu_memory_utilization=.92,max_num_seqs=96,limit_mm_per_prompt={"image":0,"video":0},seed=G)
    tok=llm.get_tokenizer(); t0=time.time();st=C.defaultdict(lambda:[0,0,0]);ntok=0;k=2;ids=0
    out=open(f"{O}/teacher_{G}.jsonl","a",encoding="utf-8")
    while time.time()-t0<B:
        P=batch(k)
        pr=[tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":p[1]}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for p in P]
        for p,o in zip(P,llm.generate(pr,SamplingParams(n=2,temperature=.7,top_p=.95,max_tokens=1000),use_tqdm=False)):
            ids+=1;s=st[p[0]]
            for c in o.outputs:
                ntok+=len(c.token_ids);s[0]+=1
                try:a=N(X(c.text),p[3])
                except IndexError:a=""
                if a and a==N(p[2],p[3]) and c.finish_reason=="stop":
                    s[1]+=1;s[2]+=len(c.token_ids);out.write(json.dumps(dict(pid=f"g{G}_{ids}",family=p[0],src=p[4],answer_type=p[3],question=p[1],answer=p[2],text=c.text,n_tokens=len(c.token_ids)),ensure_ascii=False)+"\n")
        out.flush();dt=time.time()-t0
        print(f"[gpu{G}] {dt:.0f}s prompts {ids} kept {sum(v[1] for v in st.values())}/{sum(v[0] for v in st.values())} {ntok/dt:.0f} tok/s",flush=True);k=8
    print("STATS",G,json.dumps({f:[v[0],round(v[1]/v[0],2),v[2]//max(1,v[1])] for f,v in st.items()}),flush=True)


if __name__=="__main__":          # vLLM starts a helper process that imports this file again
    main()
