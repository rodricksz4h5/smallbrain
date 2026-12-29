"""Stand-in for vLLM in tests/test_self_gen.py: attempt k of each puzzle is right for k < 3."""
import json, os
K = {x["question"]: x["answer"] for x in map(json.loads, open(os.environ["FAKE_POOL"], encoding="utf-8"))}
class SamplingParams:
    def __init__(self, **k): self.__dict__.update(k)
class T:
    def apply_chat_template(self, m, **k): assert "ANSWER" in m[0]["content"]; return m[1]["content"]
class O:
    def __init__(self, **k): self.__dict__.update(k)
class LLM:
    def __init__(self, *a, **k): pass
    def get_tokenizer(self): return T()
    def generate(self, ps, sp, use_tqdm=False):
        return [O(outputs=[O(text=f"work {k}\nANSWER: {K[p] if k < 3 else 'zzz'}", token_ids=[1] * (9 - k), finish_reason="stop") for k in range(s.n)]) for p, s in zip(ps, sp)]
