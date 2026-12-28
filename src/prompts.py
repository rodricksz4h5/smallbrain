"""Writes prompts/*.json. Worked examples come from train.jsonl only."""
import json,os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.makedirs(f"{R}/prompts",exist_ok=True)
T=[json.loads(l) for l in open(f"{R}/starter_kit/small_brain_big_reasoning_starter_kit/data/train.jsonl",encoding="utf-8")]
BR=("Solve the puzzle with brief working: short lines, only the deductions that matter. Do not restate the puzzle, do not use headings, do not re-check or start over. "
    "You have room for about 300 words. The last line must be exactly 'ANSWER: <answer>' with only the answer after the colon.")
def pick(f,d,lo,hi): return next(x for x in T if x["family"]==f and x["difficulty"]==d and lo<len(x["solution"])<hi)
S=[m for x in (pick("seating",2,500,800),pick("arith",3,150,350),pick("scheduling",1,300,600)) for m in ({"role":"user","content":x["question"]},{"role":"assistant","content":x["solution"]})]
for n,p in dict(brief=dict(system=BR,shots=[]),shots=dict(system=BR,shots=S)).items(): json.dump(p,open(f"{R}/prompts/{n}.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
