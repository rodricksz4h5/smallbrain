# %% [markdown]
# # Small Brain, Big Reasoning — submission template
# Develop and test this on Kaggle. For the final run the organisers execute it as a script,
# **offline**, on their GPU server (1x NVIDIA RTX 4000 Ada, 20 GB):
#
#     python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
#
# `weights/` is your weights download (Kaggle Dataset/Model or Hugging Face repo, as given in the submission
# form). This template expects `weights/base/` (base model) and, optionally, `weights/adapter/` (LoRA).
# The whole run, model loading included, must finish within 120 minutes.
#
# * Total <= 2.0B parameters (base model + any unmerged adapter).
# * Only the first 1,024 generated tokens per puzzle are read; the last `ANSWER: ...` line is used.
# * No solvers, parsers, tools or internet at inference — the model must produce the answer.
# * Answers must be a single line of <= 64 characters (see `validate.py`).

# %%
import csv, glob, hashlib, json, os, platform, re, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

BASE_MODEL = "/kaggle/input/YOUR-BASE-MODEL"     # e.g. an attached copy of Qwen/Qwen3-1.7B
ADAPTER = "/kaggle/input/YOUR-ADAPTER"           # set to None for zero-shot
OUTPUT = "/kaggle/working/predictions.csv"
MAX_NEW_TOKENS = 1024                            # tokens beyond 1,024 are never read by the scorer
BATCH = 48                                       # halved automatically on CUDA out-of-memory
TIME_LIMIT_S = 110 * 60                          # stop starting new batches after this (limit 120 min); files are still written
FINISH = "You have run out of space for working. Using your working above, reply with only the final line: ANSWER: <answer>"
VOTES = 5                                        # greedy pass + up to VOTES-1 sampled passes
TEMPERATURE = 0.6
VOTE_LIMIT_S = 85 * 60                           # no extra pass starts unless it should end before this
REPLICAS = 1    # one GPU, like the organisers' server; two model copies in threads crash the optional fast kernels
# was:                                  # None = one model copy per visible GPU
LOOP_REPEATS = 4                                 # stop a sequence once one reasoning line repeats this often (0 = off)
SYSTEM = "You are an expert at logic and aptitude puzzles. Solve the puzzle step by step with brief working, then finish with a final line of the form 'ANSWER: <answer>'."
# Worked examples from the provided train.jsonl, shown to the model before every puzzle
SHOTS = []
DTYPE = torch.float16
# Same rule as the official scorer (evaluate.py): the text after the LAST "ANSWER:".
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = (m[-1].strip().splitlines() or [""])[0].strip() if m else ""  # "ANSWER: " + blank must not crash the run
    n = NESTED_RE.match(ans)
    while n:  # "Final Answer:\nANSWER: X" -> X
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]  # the validator rejects answers longer than 64 characters


def weight_hashes():
    """SHA-256 of every weight file used (base model + adapter). Must match the hashes in your submission form."""
    out = {}
    for root in [BASE_MODEL] + ([ADAPTER] if ADAPTER else []):
        for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if p.endswith((".safetensors", ".bin", ".pt", ".gguf")):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 24), b""):
                        h.update(chunk)
                out[os.path.relpath(p, "/kaggle/input") if p.startswith("/kaggle/input") else p] = h.hexdigest()
    return out


def load_model(device=0):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # transformers >= 4.56 takes `dtype`; older versions only know `torch_dtype` (and would silently load fp32)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map={"": device}, **{dtype_kw: DTYPE})
    if ADAPTER:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()
    return tok, model.eval()


def n_params(model):
    """Unique parameters, the count used by the 2.0B rule (tied embeddings count once)."""
    return sum(p.numel() for p in model.parameters())


def prompt(tok, q):
    msgs = [{"role": "system", "content": SYSTEM}, *SHOTS, {"role": "user", "content": q}]
    try:  # Qwen3: non-thinking mode (thinking traces rarely fit in 1,024 tokens)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class LoopStop(StoppingCriteria):
    """Ends a sequence that is stuck in a loop (the same line >= LOOP_REPEATS times). Such outputs almost never
    reach an ANSWER line within 1,024 tokens, but they keep the whole batch running to the token cap."""

    def __init__(self, tok, prompt_len, every=32):
        self.tok, self.prompt_len, self.every = tok, prompt_len, every

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 128 or n % self.every:
            return done
        for i, t in enumerate(self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)):
            lines = [l.strip() for l in t.splitlines()[:-1] if len(l.strip()) >= 20]  # complete lines only
            if lines and max(Counter(lines).values()) >= LOOP_REPEATS:
                done[i] = True
        return done


@torch.no_grad()
def generate(tok, model, questions, sample=0):
    enc = tok([prompt(tok, q) for q in questions], return_tensors="pt", padding=True).to(model.device)
    stop = StoppingCriteriaList([LoopStop(tok, enc["input_ids"].shape[1])] if LOOP_REPEATS else [])
    gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, **(dict(do_sample=True, temperature=TEMPERATURE, top_p=0.95, top_k=0) if sample else dict(do_sample=False)), pad_token_id=tok.pad_token_id,
                         stopping_criteria=stop)
    gen = gen[:, enc["input_ids"].shape[1]:]
    lens = (gen != tok.pad_token_id).sum(dim=1).tolist()  # generated tokens per sequence (finished ones are padded)
    return [tok.decode(g, skip_special_tokens=True) for g in gen], lens


def vote_key(a):
    """Same answer in different dress ("12.", "12") counts as one vote."""
    return re.sub(r"[\s*`\"'.,;:!]+$|^[\s*`\"']+", "", a).lower().replace(" ", "")


def finish(tok, model, questions, texts):
    """Second model call for unfinished puzzles; it only sees the puzzle and its own working."""
    ps = []
    for q, t in zip(questions, texts):
        ps.append(prompt(tok, q) + t.rstrip() + "<|im_end|>\n" + tok.apply_chat_template(
            [{"role": "user", "content": FINISH}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
    enc = tok(ps, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)[:, enc["input_ids"].shape[1]:]
    return [tok.decode(g, skip_special_tokens=True) for g in gen], (gen != tok.pad_token_id).sum(dim=1).tolist()


def run_shard(k, tok, model, rows, order, answers, gens, t0, sample=0, limit=None, late=None):
    n_tok, bs, b, t_gen = 0, BATCH, 0, time.time()
    while b < len(order):
        if time.time() - t0 > (limit or TIME_LIMIT_S):
            print(f"[gpu{k}] TIME LIMIT: {len(order) - b} puzzles left unanswered")
            break
        idx = order[b:b + bs]
        try:
            texts, lens = generate(tok, model, [rows[i]["question"] for i in idx], sample)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"[gpu{k}] OOM -> batch size {bs}")
            continue
        n_tok += sum(lens)
        for i, t, n in zip(idx, texts, lens):
            answers.setdefault(rows[i]["id"], []).append(extract_answer(t))
            gens.setdefault(rows[i]["id"], []).append({"id": rows[i]["id"], "sample": sample, "n_tokens": int(n), "text": t})
        miss = [(i, t) for i, t in zip(idx, texts) if not extract_answer(t)]
        if miss:
            ft, fl = finish(tok, model, [rows[i]["question"] for i, _ in miss], [t for _, t in miss])
            n_tok += sum(fl)
            for (i, _), t, n in zip(miss, ft, fl):
                late.setdefault(rows[i]["id"], []).append(extract_answer(t))
                gens[rows[i]["id"]].append({"id": rows[i]["id"], "sample": 100 + sample, "n_tokens": int(n), "text": t})
        b += len(idx)
        dt = max(time.time() - t_gen, 1e-6)
        print(f"[gpu{k}] {b}/{len(order)} done, {dt:.0f}s, {n_tok / dt:.0f} tok/s, mean {n_tok / b:.0f} tok/puzzle")
    return n_tok


def solve(input_path, output_path=OUTPUT):
    t0 = time.time()
    rows = [json.loads(l) for l in open(input_path, encoding="utf-8-sig") if l.strip()]
    n_gpu = torch.cuda.device_count()
    reps = REPLICAS or max(1, n_gpu)
    models = [load_model(k % n_gpu) for k in range(reps)]  # own tokenizer per replica (thread safety)
    print(f"{reps} model replica(s) on {n_gpu} GPU(s) loaded in {time.time() - t0:.0f}s; {len(rows)} puzzles")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))
    answers, gens, late = {}, {}, {}
    t_pass = time.time()
    with ThreadPoolExecutor(reps) as ex:  # generate() releases the GIL inside CUDA kernels
        futs = [ex.submit(run_shard, k, *models[k], rows, order[k::reps], answers, gens, t0, late=late) for k in range(reps)]
        n_tok = sum(f.result() for f in futs)
        for v in range(1, VOTES):
            took = (time.time() - t_pass) if v == 1 else max(took, time.time() - t_pass)
            if time.time() - t0 + 1.15 * took > VOTE_LIMIT_S:
                print(f"no time for sample {v}"); break
            t_pass = time.time()
            torch.manual_seed(v)
            futs = [ex.submit(run_shard, k, *models[k], rows, order[k::reps], answers, gens, t0, v, VOTE_LIMIT_S, late) for k in range(reps)]
            n_tok += sum(f.result() for f in futs)
    n_samples = sum(len(g) for g in gens.values()) / max(1, len(gens))
    for q, a in answers.items():                        # majority vote over non-empty answers; first seen (greedy) wins ties
        a = a if any(vote_key(x) for x in a) else late.get(q, [])   # final-answer calls count only if no pass finished
        c = Counter(vote_key(x) for x in a if vote_key(x))
        best = c.most_common(1)[0][0] if c else ""
        answers[q] = next((x for x in a if vote_key(x) == best), "") if best else ""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([r["id"], answers.get(r["id"], "")])
    # One line per generation call: {id, sample, n_tokens, text}. Several samples per puzzle (voting) -> sample 0, 1, ...
    with open(os.path.join(os.path.dirname(os.path.abspath(output_path)), "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in gens:
                for g in gens[r["id"]]:
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
    info = {"n_params": n_params(models[0][1]), "base_model": BASE_MODEL, "adapter": ADAPTER,
            "weight_sha256": weight_hashes(), "n_puzzles": len(rows), "n_answered": len(gens),
            "mean_generated_tokens": n_tok / max(1, len(rows)), "replicas": reps, "mean_samples": n_samples,
            "gpus": [torch.cuda.get_device_name(k) for k in range(n_gpu)],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "wall_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(os.path.dirname(os.path.abspath(output_path)), "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"parameters: {info['n_params']:,} (limit 2,000,000,000)")
    print(f"wrote {output_path}: {sum(1 for a in answers.values() if a)}/{len(rows)} non-empty answers, "
          f"mean {n_tok / len(rows):.0f} generated tokens/puzzle, total {time.time() - t0:.0f}s")
    return output_path


# %%
# Entry point. On Kaggle: finds test_inputs.jsonl / dev_unlabeled.jsonl under /kaggle/input and uses the paths
# above. On the organisers' server: python solve.py --input ... --output-dir ... --weights-dir ...
def find_input():
    for name in ("test_inputs.jsonl", "dev_unlabeled.jsonl"):
        hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError("no test_inputs.jsonl or dev_unlabeled.jsonl under /kaggle/input — attach the data")


import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--input")
_ap.add_argument("--output-dir")
_ap.add_argument("--weights-dir")
_args, _ = _ap.parse_known_args()  # parse_known_args: also works inside Jupyter
if _args.weights_dir:
    BASE_MODEL = os.path.join(_args.weights_dir, "base")
    _ad = os.path.join(_args.weights_dir, "adapter")
    ADAPTER = _ad if os.path.isdir(_ad) else None
if _args.output_dir:
    OUTPUT = os.path.join(_args.output_dir, "predictions.csv")
INPUT = _args.input or os.environ.get("SOLVE_INPUT") or find_input()
print(solve(INPUT, OUTPUT))
