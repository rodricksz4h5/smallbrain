"""src/solve.py = organisers' solve.py + (1) empty-ANSWER crash fix, (2) prompt/precision switches for experiments."""
import os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s=open(f"{R}/starter_kit/small_brain_big_reasoning_starter_kit/solve.py",encoding="utf-8").read()
def sub(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
sub('ans = m[-1].strip().splitlines()[0].strip() if m else ""','ans = (m[-1].strip().splitlines() or [""])[0].strip() if m else ""  # "ANSWER: " + blank must not crash the run')
sub('msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]','msgs = [{"role": "system", "content": SYSTEM}, *SHOTS, {"role": "user", "content": q}]')
sub('# Same rule as the official scorer','if os.environ.get("SB_PROMPT"):  # experiment switch: {"system": str, "shots": [messages]}\n    _p = json.load(open(os.environ["SB_PROMPT"], encoding="utf-8")); SYSTEM, SHOTS = _p["system"], _p["shots"]\nelse:\n    SHOTS = []\nDTYPE = getattr(torch, os.environ.get("SB_DTYPE", "float16"))\n# Same rule as the official scorer')
sub('**{dtype_kw: torch.float16})','**{dtype_kw: DTYPE})')
open(f"{R}/src/solve.py","w",encoding="utf-8",newline="\n").write(s)
