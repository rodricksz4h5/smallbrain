"""submission/solve.py + voting. After the greedy pass, extra sampled passes run only while the clock allows; the majority ANSWER wins, ties go to greedy.
Only the model's own ANSWER lines are compared - the puzzle text is never read by code."""
import os,sys
SRC=sys.argv[1] if len(sys.argv)>1 else "solve.py";OUT=sys.argv[2] if len(sys.argv)>2 else "solve_vote.py"
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));s=open(f"{R}/submission/{SRC}",encoding="utf-8").read()
def sub(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
sub('REPLICAS = None ','VOTES = 5                                        # greedy pass + up to VOTES-1 sampled passes\nTEMPERATURE = 0.6\nVOTE_LIMIT_S = 85 * 60                           # no extra pass starts unless it should end before this\nREPLICAS = 1    # one GPU, like the organisers\' server; two model copies in threads crash the optional fast kernels\n# was: ')
sub('def generate(tok, model, questions):','def generate(tok, model, questions, sample=0):')
sub('do_sample=False, pad_token_id','**(dict(do_sample=True, temperature=TEMPERATURE, top_p=0.95, top_k=0) if sample else dict(do_sample=False)), pad_token_id')
sub('def run_shard(k, tok, model, rows, order, answers, gens, t0):','def vote_key(a):\n    """Same answer in different dress ("12.", "12") counts as one vote."""\n    return re.sub(r"[\\s*`\\"\'.,;:!]+$|^[\\s*`\\"\']+", "", a).lower().replace(" ", "")\n\n\ndef run_shard(k, tok, model, rows, order, answers, gens, t0, sample=0, limit=None):')
sub('if time.time() - t0 > TIME_LIMIT_S:','if time.time() - t0 > (limit or TIME_LIMIT_S):')
sub('texts, lens = generate(tok, model, [rows[i]["question"] for i in idx])','texts, lens = generate(tok, model, [rows[i]["question"] for i in idx], sample)')
sub('answers[rows[i]["id"]] = extract_answer(t)','answers.setdefault(rows[i]["id"], []).append(extract_answer(t))')
sub('gens[rows[i]["id"]] = {"id": rows[i]["id"], "sample": 0, "n_tokens": int(n), "text": t}','gens.setdefault(rows[i]["id"], []).append({"id": rows[i]["id"], "sample": sample, "n_tokens": int(n), "text": t})')
sub('        n_tok = sum(f.result() for f in futs)\n','''        n_tok = sum(f.result() for f in futs)
        for v in range(1, VOTES):
            took = (time.time() - t_pass) if v == 1 else max(took, time.time() - t_pass)
            if time.time() - t0 + 1.15 * took > VOTE_LIMIT_S:
                print(f"no time for sample {v}"); break
            t_pass = time.time()
            torch.manual_seed(v)
            futs = [ex.submit(run_shard, k, *models[k], rows, order[k::reps], answers, gens, t0, v, VOTE_LIMIT_S) for k in range(reps)]
            n_tok += sum(f.result() for f in futs)
    n_samples = sum(len(g) for g in gens.values()) / max(1, len(gens))
    for q, a in answers.items():                        # majority vote over non-empty answers; first seen (greedy) wins ties
        c = Counter(vote_key(x) for x in a if vote_key(x))
        best = c.most_common(1)[0][0] if c else ""
        answers[q] = next((x for x in a if vote_key(x) == best), "") if best else ""
''')
sub('    answers, gens = {}, {}\n','    answers, gens = {}, {}\n    t_pass = time.time()\n')
sub('f.write(json.dumps(gens[r["id"]], ensure_ascii=False) + "\\n")','for g in gens[r["id"]]:\n                    f.write(json.dumps(g, ensure_ascii=False) + "\\n")')
sub('"replicas": reps,','"replicas": reps, "mean_samples": n_samples,')
# final-answer call: if a pass ends without an ANSWER line, the model reads its own working and writes that line itself
sub('def run_shard(','def finish(tok, model, questions, texts):\n    """Second model call for unfinished puzzles; it only sees the puzzle and its own working."""\n    ps = []\n    for q, t in zip(questions, texts):\n        ps.append(prompt(tok, q) + t.rstrip() + "<|im_end|>\\n" + tok.apply_chat_template(\n            [{"role": "user", "content": FINISH}], tokenize=False, add_generation_prompt=True, enable_thinking=False))\n    enc = tok(ps, return_tensors="pt", padding=True).to(model.device)\n    with torch.no_grad():\n        gen = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)[:, enc["input_ids"].shape[1]:]\n    return [tok.decode(g, skip_special_tokens=True) for g in gen], (gen != tok.pad_token_id).sum(dim=1).tolist()\n\n\ndef run_shard(')
sub('VOTES = 5 ','FINISH = "You have run out of space for working. Using your working above, reply with only the final line: ANSWER: <answer>"\nVOTES = 5 ')
sub('        b += len(idx)\n','        miss = [(i, t) for i, t in zip(idx, texts) if not extract_answer(t)]\n        if miss:\n            ft, fl = finish(tok, model, [rows[i]["question"] for i, _ in miss], [t for _, t in miss])\n            n_tok += sum(fl)\n            for (i, _), t, n in zip(miss, ft, fl):\n                late.setdefault(rows[i]["id"], []).append(extract_answer(t))\n                gens[rows[i]["id"]].append({"id": rows[i]["id"], "sample": 100 + sample, "n_tokens": int(n), "text": t})\n        b += len(idx)\n')
sub('answers, gens, t0, sample=0, limit=None)','answers, gens, t0, sample=0, limit=None, late=None)')
s=s.replace('answers, gens, t0, v, VOTE_LIMIT_S)','answers, gens, t0, v, VOTE_LIMIT_S, late)')
assert s.count('answers, gens, t0) for k')==1,s.count('answers, gens, t0) for k')
s=s.replace('answers, gens, t0) for k','answers, gens, t0, late=late) for k')
sub('    answers, gens = {}, {}\n','    answers, gens, late = {}, {}, {}\n')
sub('        c = Counter(vote_key(x) for x in a if vote_key(x))\n','        a = a if any(vote_key(x) for x in a) else late.get(q, [])   # final-answer calls count only if no pass finished\n        c = Counter(vote_key(x) for x in a if vote_key(x))\n')
sub("dt = time.time() - t_gen","dt = max(time.time() - t_gen, 1e-6)")
open(f"{R}/submission/{OUT}","w",encoding="utf-8",newline="\n").write(s);compile(s,"v","exec");print("vote ok")
