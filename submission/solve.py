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
import argparse, csv, glob, hashlib, json, os, platform, re, shutil, signal, struct, subprocess, sys, time
from collections import Counter
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

BASE_MODEL = "/kaggle/input/YOUR-BASE-MODEL"     # e.g. an attached copy of Qwen/Qwen3-1.7B
ADAPTER = "/kaggle/input/YOUR-ADAPTER"           # set to None for zero-shot
OUTPUT = "/kaggle/working/predictions.csv"
MAX_NEW_TOKENS = 1024                            # tokens beyond 1,024 are never read by the scorer
BATCH = 48                                       # halved automatically on CUDA out-of-memory
TIME_LIMIT_S = 110 * 60                          # stop starting new batches after this (limit 120 min); files are still written
MAX_VOTES = 40                                   # one greedy attempt + sampled ones while time allows; the majority ANSWER wins
TEMPERATURE = 0.6
VOTE_LIMIT_S = int(os.environ.get("SB_VOTE_LIMIT_S", 90 * 60))   # a new round of attempts starts only if it should end before this
VLLM_START_S = 20 * 60                           # vLLM must be ready by then, otherwise the plain transformers path runs
VLLM_FIRST_S = 40 * 60                           # the first round must be finished by then, so that the fallback still has time
VLLM_RETRY_S = 15 * 60                           # a second vLLM attempt is made only if the first one failed before this
VLLM_STOP_S = 100 * 60                           # vLLM is stopped here at the latest; finished rounds are kept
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


def majority(answers):
    """Most frequent non-empty answer; the earliest one (greedy first) wins ties. Only the model's ANSWER lines are used."""
    c = Counter(vote_key(a) for a in answers if vote_key(a))
    if not c:
        return ""
    best = c.most_common(1)[0][0]
    return next(a for a in answers if vote_key(a) == best)


def room_for_another(t0, longest):
    return time.time() - t0 + 1.15 * longest < VOTE_LIMIT_S


# ---------- fast path: vLLM in a separate process, so a crash or hang there cannot stop the run ----------
def merge_adapter(base, adapter, out):
    """Adds the LoRA update to the base weights and writes one model folder, so only one set of weights is loaded."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    if cfg["peft_type"] != "LORA" or any(cfg.get(k) for k in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "fan_in_fan_out")):
        raise ValueError("unexpected adapter type")
    lora, tensors, used = {}, {}, set()
    with safe_open(os.path.join(adapter, "adapter_model.safetensors"), "pt") as h:
        for k in h.keys():
            m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", k)
            lora.setdefault(m[1], {})[m[2]] = h.get_tensor(k).float()
    for p in sorted(glob.glob(os.path.join(base, "*.safetensors"))):
        with safe_open(p, "pt") as h:
            for k in h.keys():
                t, m = h.get_tensor(k), k.replace("model.language_model.", "model.").removesuffix(".weight")
                if m in lora:
                    t = (t.float() + cfg["lora_alpha"] / cfg["r"] * (lora[m]["B"] @ lora[m]["A"])).to(t.dtype)
                    used.add(m)
                tensors[k] = t
    if used != set(lora):
        raise ValueError("some adapter layers were not found in the base model")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    for p in glob.glob(os.path.join(base, "*")):
        if os.path.isfile(p) and not p.endswith(".safetensors"):
            shutil.copy(p, out)
    print(f"merged {len(used)} adapter layers", flush=True)
    return out


def vllm_worker(rows, out_path, t0):
    """Writes one JSON line per puzzle and round, then a line {"round_done": v}."""
    from vllm import LLM, SamplingParams
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    model_dir = merge_adapter(BASE_MODEL, ADAPTER, out_path + ".model") if ADAPTER else BASE_MODEL
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    llm = LLM(model_dir, dtype="bfloat16" if bf16 else "float16", max_model_len=4096, gpu_memory_utilization=0.85,
              max_num_seqs=128, seed=0, **(dict(enforce_eager=True, attention_config={"backend": "TRITON_ATTN"}) if os.environ.get("SB_SAFE") == "1" else {}))
    prompts = [prompt(tok, r["question"]) for r in rows]
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ready": round(time.time() - t0, 1)}) + "\n"); f.flush()
        longest = 0
        for v in range(MAX_VOTES):
            if v and not room_for_another(t0, longest):
                print(f"no time for round {v}", flush=True)
                break
            t = time.time()
            sp = [SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0) if v == 0 else
                  SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_p=0.95, seed=1000003 * v + i) for i in range(len(rows))]
            for r, o in zip(rows, llm.generate(prompts, sp, use_tqdm=False)):
                f.write(json.dumps({"id": r["id"], "sample": v, "n_tokens": len(o.outputs[0].token_ids), "text": o.outputs[0].text}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"round_done": v}) + "\n"); f.flush()
            longest = max(longest, time.time() - t)
            print(f"[vllm] round {v} done in {time.time() - t:.0f}s, total {time.time() - t0:.0f}s", flush=True)


def read_rounds(path):
    """Generations of complete rounds only: {sample: {id: generation}}."""
    rounds, done, ready = {}, set(), False              # ready = the model has started
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    g = json.loads(line)
                except json.JSONDecodeError:            # line cut off when the process was stopped
                    continue
                if "round_done" in g:
                    done.add(g["round_done"])
                elif "ready" in g:
                    ready = True
                else:
                    rounds.setdefault(g["sample"], {})[g["id"]] = g
    return {v: rounds[v] for v in sorted(done)}, ready


def run_vllm(input_path, out_dir, t0):
    """Normal settings first; after an early crash, one retry with the simplest settings."""
    for safe in ("0", "1"):
        if safe == "1" and time.time() - t0 > VLLM_RETRY_S:
            break
        rounds = run_vllm_once(input_path, out_dir, t0, safe)
        if rounds:
            return rounds
    return {}


def run_vllm_once(input_path, out_dir, t0, safe):
    path = os.path.join(out_dir, "vllm_rounds.tmp")
    if os.path.exists(path):
        os.remove(path)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "SB_SAFE": safe,
           "VLLM_USE_FLASHINFER_SAMPLER": "0",          # that sampler compiles code at run time and crashes without nvcc
           "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "PYTHONUTF8": "1"}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    cmd = [sys.executable, os.path.abspath(__file__), "--vllm-worker", path, "--input", os.path.abspath(input_path),
           "--base-model", os.path.abspath(BASE_MODEL), "--t0", repr(t0)] + (["--adapter", os.path.abspath(ADAPTER)] if ADAPTER else [])
    try:
        p = subprocess.Popen(cmd, env=env, start_new_session=True)
    except Exception as e:
        print("vLLM did not start:", e, flush=True)
        return {}
    ready = first = False
    while p.poll() is None:
        time.sleep(2)
        used = time.time() - t0
        if not first:
            r, ready = read_rounds(path)
            first = 0 in r
        if used > VLLM_STOP_S or (not ready and used > VLLM_START_S) or (not first and used > VLLM_FIRST_S):
            print(f"stopping vLLM after {used:.0f}s (ready: {ready}, first round: {first})", flush=True)
            break
    try:                                                 # also ends vLLM's own helper processes, which frees the GPU
        os.killpg(p.pid, signal.SIGKILL) if hasattr(os, "killpg") else p.kill()
    except ProcessLookupError:
        pass
    p.wait()
    shutil.rmtree(path + ".model", ignore_errors=True)
    rounds, _ = read_rounds(path)
    if os.path.exists(path):
        os.remove(path)
    print(f"vLLM exit code {p.returncode}, complete rounds: {len(rounds)}", flush=True)
    return rounds if 0 in rounds else {}


# ---------- fallback path: plain transformers ----------
def transformers_round(tok, model, rows, v, t0, limit):
    """One attempt per puzzle, in batches of similar length. Returns {id: generation}; incomplete if the limit is reached."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))
    out, b, bs, t = {}, 0, BATCH, time.time()
    while b < len(order):
        if time.time() - t0 > limit:
            print(f"TIME LIMIT: round {v} stopped with {len(order) - b} puzzles left", flush=True)
            break
        idx = order[b:b + bs]
        try:
            texts, lens = generate(tok, model, [rows[i]["question"] for i in idx], v)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"OOM -> batch size {bs}", flush=True)
            continue
        for i, x, n in zip(idx, texts, lens):
            out[rows[i]["id"]] = {"id": rows[i]["id"], "sample": v, "n_tokens": int(n), "text": x}
        b += len(idx)
        print(f"[transformers] round {v}: {b}/{len(order)} done, {time.time() - t:.0f}s", flush=True)
    return out


def run_transformers(rows, t0):
    tok, model = load_model(0)
    t, rounds = time.time(), {}
    rounds[0] = transformers_round(tok, model, rows, 0, t0, TIME_LIMIT_S)
    longest = time.time() - t
    for v in range(1, MAX_VOTES):
        if not room_for_another(t0, longest):
            print(f"no time for round {v}", flush=True)
            break
        t = time.time()
        torch.manual_seed(v)
        rounds[v] = transformers_round(tok, model, rows, v, t0, VLLM_STOP_S)
        longest = max(longest, time.time() - t)
    return rounds


def count_params(folder):
    """Parameters stored in the weight files (each tensor once), the count used by the 2.0B rule."""
    n = 0
    for p in glob.glob(os.path.join(folder, "*.safetensors")):
        with open(p, "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for k, v in head.items():
            if k != "__metadata__":
                m = 1
                for d in v["shape"]:
                    m *= d
                n += m
    return n


def solve(input_path, output_path=OUTPUT):
    t0 = time.time()
    rows = [json.loads(l) for l in open(input_path, encoding="utf-8-sig") if l.strip()]
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    engine, rounds = "vllm", {}
    if not os.environ.get("SB_NO_VLLM"):
        rounds = run_vllm(input_path, out_dir, t0)
    if not rounds:
        engine, rounds = "transformers", run_transformers(rows, t0)
    gens = {r["id"]: [rounds[v][r["id"]] for v in rounds if r["id"] in rounds[v]] for r in rows}
    answers = {q: majority([extract_answer(g["text"]) for g in gs]) for q, gs in gens.items()}
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([r["id"], answers[r["id"]]])
    # One line per generation call: {id, sample, n_tokens, text}. Several samples per puzzle (voting) -> sample 0, 1, ...
    with open(os.path.join(out_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            for g in gens[r["id"]]:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
    n_par = count_params(BASE_MODEL)                     # the adapter is merged into these weights before inference
    n_tok = sum(g["n_tokens"] for gs in gens.values() for g in gs)
    info = {"n_params": n_par, "adapter_params_before_merge": count_params(ADAPTER) if ADAPTER else 0, "base_model": BASE_MODEL, "adapter": ADAPTER, "weight_sha256": weight_hashes(), "n_puzzles": len(rows),
            "n_answered": sum(1 for a in answers.values() if a), "engine": engine, "rounds": len(rounds),
            "mean_generated_tokens": n_tok / max(1, len(rows)),
            "gpus": [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "wall_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"parameters: {n_par:,} (limit 2,000,000,000)")
    print(f"wrote {output_path}: {info['n_answered']}/{len(rows)} non-empty answers, {len(rounds)} rounds with {engine}, "
          f"mean {info['mean_generated_tokens']:.0f} generated tokens/puzzle, total {time.time() - t0:.0f}s")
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


if __name__ == "__main__":                       # vLLM's helper process imports this file again; it must not start a second run
    _ap = argparse.ArgumentParser()
    for _a in ("--input", "--output-dir", "--weights-dir", "--vllm-worker", "--base-model", "--adapter", "--t0"):
        _ap.add_argument(_a)
    _args, _ = _ap.parse_known_args()            # parse_known_args: also works inside Jupyter
    if _args.vllm_worker:
        BASE_MODEL, ADAPTER = _args.base_model, _args.adapter
        vllm_worker([json.loads(l) for l in open(_args.input, encoding="utf-8-sig") if l.strip()], _args.vllm_worker, float(_args.t0))
        sys.exit(0)
    if _args.weights_dir:
        BASE_MODEL = os.path.join(_args.weights_dir, "base")
        _ad = os.path.join(_args.weights_dir, "adapter")
        ADAPTER = _ad if os.path.isdir(_ad) else None
    if _args.output_dir:
        OUTPUT = os.path.join(_args.output_dir, "predictions.csv")
    INPUT = _args.input or os.environ.get("SOLVE_INPUT") or find_input()
    print(solve(INPUT, OUTPUT))
