"""Round 4 data: the model answers practice puzzles several times; its correct solutions are kept with the share of correct attempts.
python self_gen.py POOL OUT_JSONL BUDGET_SECONDS MODEL_DIR PROMPT_JSON KIT_DIR [SHARD/SHARDS]   (MODEL_DIR: adapter already merged)
Wrong attempts are kept too: together with a correct one they form a training pair."""
import collections as C, json, os, random, sys, time

N, BLOCK = int(os.environ.get("SELF_N", 8)), int(os.environ.get("SELF_BLOCK", 512))
EXTRA = json.loads(os.environ.get("SELF_LLM", "{}"))                 # extra vLLM settings, used for the large teacher


def main():
    pool, out, budget, model, prompt, kit = sys.argv[1:7]
    sys.path.insert(0, kit)
    from evaluate import extract_answer as X, normalize_answer as norm
    from vllm import LLM, SamplingParams
    import torch
    P = json.load(open(prompt, encoding="utf-8")); system = P["system"]; assert not P.get("shots")
    rows = [json.loads(l) for l in open(pool, encoding="utf-8")]
    random.Random(4).shuffle(rows)                                    # so that any cut-off point is a fair mix of types
    i, n = map(int, (sys.argv[7] if len(sys.argv) > 7 else '0/1').split('/')); rows = rows[i::n]
    done = {json.loads(l)["question"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    rows = [r for r in rows if r["question"] not in done]; print("to do", len(rows), "already done", len(done), flush=True)
    llm = LLM(model, dtype="bfloat16" if torch.cuda.is_bf16_supported(including_emulation=False) else "float16", max_model_len=4096, gpu_memory_utilization=.88, max_num_seqs=256, seed=0, **EXTRA)
    tok = llm.get_tokenizer(); t0 = time.time(); st = C.defaultdict(lambda: [0, 0]); ntok = 0
    for b in range(0, len(rows), BLOCK):
        if time.time() - t0 > float(budget):
            break
        part = rows[b:b + BLOCK]
        ps = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in part]
        sp = [SamplingParams(n=N, temperature=.7, top_p=.95, max_tokens=1024, seed=b + i) for i in range(len(part))]
        with open(out, "a", encoding="utf-8") as h:                   # a line is written for every puzzle, also when no attempt is right
            for r, o in zip(part, llm.generate(ps, sp, use_tqdm=False)):
                good, bad = [], []
                for c in o.outputs:
                    ntok += len(c.token_ids)
                    try:
                        a = norm(X(c.text), r["answer_type"])
                    except Exception:
                        a = ""
                    if a and a == norm(r["answer"], r["answer_type"]) and c.finish_reason == "stop":
                        good.append((len(c.token_ids), c.text))
                    else:
                        bad.append((len(c.token_ids), c.text, c.finish_reason))
                st[r["family"]][0] += len(good); st[r["family"]][1] += N
                h.write(json.dumps({**r, "correct": len(good), "attempts": N, "texts": [x for _, x in sorted(good)[:3]], "n_tokens": [n for n, _ in sorted(good)[:3]],
                                    "wrong": [dict(text=x, n_tokens=n, finish=f) for n, x, f in sorted(bad, key=lambda z: (z[2] != "stop", z[0]))[:3]]}, ensure_ascii=False) + "\n")
        dt = time.time() - t0
        print(f"[self] {dt:.0f}s puzzles {b + len(part)}/{len(rows)} correct {sum(v[0] for v in st.values())}/{sum(v[1] for v in st.values())} {ntok / dt:.0f} tok/s", flush=True)
    print("STATS", json.dumps({f: round(a / n, 2) for f, (a, n) in st.items()}), flush=True)


if __name__ == "__main__":
    main()
