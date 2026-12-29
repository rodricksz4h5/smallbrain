"""Round 4 training: the model learns from pairs of its own attempts at the same puzzle (iterative reasoning preference optimisation).
loss = -log sigmoid(beta * [(log p - log p_start)(right) - (log p - log p_start)(wrong)])  +  nll * cross-entropy(right)
Rows without a wrong attempt use the cross-entropy part only. p_start is the starting model (LoRA switched off).

python src/train_pairs.py --model MERGED_START_MODEL --train pairs.jsonl --out runs/r4
Rows: {"question", "solution", "wrong" (optional), "wrong_cut" (true if the wrong attempt hit the token limit)}"""
import argparse, json, math, os, random, sys, time
import torch, torch.nn.functional as F, torch.utils.checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import build_prompt, write_training_logs


def seq_logp(base, ids, att, lab, amp, dtype):
    """Sum of log-probabilities of the answer tokens for every sequence, and the token counts. Logits are made in checkpointed blocks."""
    with torch.autocast(ids.device.type, dtype=dtype, enabled=amp):
        h = base.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
        y = lab[:, 1:]; keep = y != -100; hk, yk = h[keep], y[keep]
        def block(a, b): return -F.cross_entropy(base.lm_head(a).float(), b, reduction="none")
        lp = torch.cat([torch.utils.checkpoint.checkpoint(block, hk[i:i + 512], yk[i:i + 512], use_reentrant=False) for i in range(0, len(yk), 512)])
    n = keep.sum(1); who = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
    return torch.zeros(len(n), device=n.device).index_add(0, who, lp), n


def main():
    ap = argparse.ArgumentParser()
    for a, t, d in (("--model", str, None), ("--train", str, None), ("--out", str, None), ("--lr", float, 5e-5), ("--rank", int, 16), ("--epochs", int, 1), ("--beta", float, .1), ("--nll", float, 1.0),
                    ("--micro", int, 2), ("--accum", int, 8), ("--max-len", int, 1500), ("--seed", int, 0), ("--n", int, 10 ** 9), ("--targets", str, "all-linear"), ("--device", str, "cuda"), ("--max-hours", float, 9)):
        ap.add_argument(a, type=t, default=d)
    args = ap.parse_args(); t0 = time.time(); os.makedirs(args.out, exist_ok=True); dev = args.device; amp, dtype = dev == "cuda", torch.float16
    tok = AutoTokenizer.from_pretrained(args.model); pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = [json.loads(l) for l in open(args.train, encoding="utf-8")]; random.Random(args.seed).shuffle(rows); rows = rows[:args.n]
    def enc(q, a, cut=False):
        p = tok(build_prompt(tok, q), add_special_tokens=False)["input_ids"]; x = tok(a + ("" if cut else tok.eos_token), add_special_tokens=False)["input_ids"]
        return p + x, [-100] * len(p) + x
    D = []
    for r in rows:
        g = enc(r["question"], r["solution"]); b = enc(r["question"], r["wrong"], r.get("wrong_cut", False)) if r.get("wrong") else None
        if max(len(g[0]), len(b[0]) if b else 0) <= args.max_len: D.append((g, b))
    print(f"rows {len(rows)}, used {len(D)}, with a wrong attempt {sum(b is not None for _, b in D)}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": dev if dev == "cpu" else 0}, dtype=dtype if amp else torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads(); model.config.use_cache = False; torch.manual_seed(args.seed)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=args.targets))
    P = [p for p in model.parameters() if p.requires_grad]
    for p in P: p.data = p.data.float()
    base = model.get_base_model(); model.train(); opt = torch.optim.AdamW(P, lr=args.lr, weight_decay=0.0); scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step_n = args.micro * args.accum; total = args.epochs * (len(D) // step_n); warm = max(1, int(.05 * total)); hist, acc, step = [], [], 0
    def batch(S):
        m = max(len(i) for i, _ in S)
        ids = torch.tensor([i + [pad] * (m - len(i)) for i, _ in S]); lab = torch.tensor([l + [-100] * (m - len(l)) for _, l in S]); att = torch.tensor([[1] * len(i) + [0] * (m - len(i)) for i, _ in S])
        return ids.to(dev), att.to(dev), lab.to(dev)
    for ep in range(args.epochs):
        rng = random.Random(args.seed + 1 + ep); order = D[:]; rng.shuffle(order); size = lambda z: max(len(z[0][0]), len(z[1][0]) if z[1] else 0)
        mb = []
        for c in range(0, len(order), 64 * args.micro):                        # similar lengths together, then shuffled
            ch = sorted(order[c:c + 64 * args.micro], key=size); mb += [ch[k:k + args.micro] for k in range(0, len(ch), args.micro)]
        rng.shuffle(mb)
        for s in range(0, len(mb) - args.accum + 1, args.accum):
            if time.time() - t0 > args.max_hours * 3600: print("time limit"); total = step; break
            lr = args.lr * (min(1, (step + 1) / warm) if step < warm else .5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            for g in opt.param_groups: g["lr"] = lr
            for b in mb[s:s + args.accum]:
                pairs = [z for z in b if z[1]]; S = [z[0] for z in b] + [z[1] for z in pairs]; ids, att, lab = batch(S)
                if pairs:
                    with torch.no_grad(), model.disable_adapter(): ref, _ = seq_logp(base, ids, att, lab, amp, dtype)
                lp, n = seq_logp(base, ids, att, lab, amp, dtype); k = len(b)
                nll = -(lp[:k] / n[:k]).mean(); loss = args.nll * nll; m = dict(nll=nll.item())
                if pairs:
                    good = torch.tensor([i for i, z in enumerate(b) if z[1]], device=lp.device); d = (lp[good] - ref[good]) - (lp[k:] - ref[k:]); pref = -F.logsigmoid(args.beta * d).mean() * len(pairs) / k
                    loss = loss + pref; m.update(pref=(pref * k / len(pairs)).item(), right=(d > 0).float().mean().item(), margin=d.mean().item())
                scaler.scale(loss / args.accum).backward(); acc.append(m)
            scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(P, 1.0)); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 or step in (1, total):
                mean = {q: round(sum(a[q] for a in acc if q in a) / max(1, sum(q in a for a in acc)), 4) for q in ("nll", "pref", "right", "margin")}; hist.append(dict(step=step, lr=lr, grad_norm=round(gn, 3), **mean)); acc = []
                print(f"step {step}/{total} {time.time() - t0:.0f}s", hist[-1], flush=True)
    if amp: print("peak GPU memory GiB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    assert all(torch.isfinite(p).all() for p in P), "training diverged"
    model.save_pretrained(os.path.join(args.out, "adapter"))
    class T: pass
    t = T(); t.args = T(); t.args.to_dict = lambda: vars(args); t.state = T(); t.state.log_history = hist; t.state.global_step = step
    print("training logs written to", write_training_logs(args.out, args, t, t0))


if __name__ == "__main__":
    main()
