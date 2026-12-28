"""Pre-generate reasoning-gym (Apache-2.0) puzzles -> data_gen/rg_pool.jsonl. pycosat (compiled, unused by most tasks) is stubbed; tasks needing it are skipped."""
import sys,types,re,json,time
try: import pycosat
except ImportError:
    m=types.ModuleType("pycosat")
    def no(*a,**k): raise RuntimeError("needs pycosat")
    m.solve=m.itersolve=no; sys.modules["pycosat"]=m
from unittest.mock import MagicMock
for _ in range(12):                               # drawing-only packages that are not installed: stub them
    try: import reasoning_gym as rg; break
    except ModuleNotFoundError as e:
        print("stub",e.name); sys.modules[e.name]=MagicMock()
        for k in [k for k in sys.modules if k.startswith(("reasoning_gym","arckit"))]: del sys.modules[k]
RG="aiw base_conversion binary_alternation basic_arithmetic caesar_cipher chain_sum course_schedule family_relationships gcd lcm leg_counting letter_counting needle_haystack number_sequence simple_equations simple_geometry spell_backward zebra_puzzles".split()
with open("data_gen/rg_pool.jsonl","w",encoding="utf-8",newline="\n") as f:
    for n in RG:
        t=time.time();c=0;ex=""
        try:
            for e in rg.create_dataset(n,size=700,seed=77):
                q,a=e["question"].strip(),str(e["answer"]).strip()
                if len(q)<1300 and 0<len(a)<=24 and "\n" not in a:
                    ty="integer" if re.fullmatch(r"-?\d+",a) else "decimal" if re.fullmatch(r"-?\d+\.\d+",a) else "word"
                    f.write(json.dumps(dict(family=n,question=q,answer=a,answer_type=ty),ensure_ascii=False)+"\n");c+=1;ex=ex or (q[-130:].replace("\n"," / ")+" => "+a)
                if time.time()-t>6:break
        except Exception as x:ex="FAIL "+repr(x)[:120]
        print(f"{n:24s} {c:4d} {time.time()-t:4.1f}s | {ex}")
