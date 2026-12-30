"""Stand-in for vLLM in tests/test_fast.py. FAKE_VLLM = ok | crash | hang | die_round2"""
import os, re, time
M = os.environ.get("FAKE_VLLM", "ok")
class SamplingParams:
    def __init__(self, **k): self.__dict__.update(k); assert k["max_tokens"] == 1024
class _O: pass
class LLM:
    def __init__(self, *a, **k):
        self.n = 0
        assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
        if M == "crash_once" and not k.get("enforce_eager"): raise RuntimeError("fake crash with normal settings")
        if M == "crash": raise RuntimeError("fake vLLM crash")
        if M == "hang": time.sleep(600)
    def generate(self, prompts, sp, use_tqdm=False):
        v = self.n; self.n += 1; assert (sp[0].temperature == 0) == (v == 0); assert all("Puzzle" in p for p in prompts)
        if M == "hang_round0": time.sleep(600)
        if M == "die_round2" and v == 2: os._exit(1)
        out = []
        for i, p in enumerate(prompts):
            c = _O(); q = int(re.findall(r"Puzzle (\d+)", p)[-1]); c.text = "work\nANSWER: " + (["5", "7", "7."][v % 3] if q == 0 else "" if q == 1 and v == 0 else f"a{q}"); c.token_ids = [1] * 9
            o = _O(); o.outputs = [c]; out.append(o)
        return out
