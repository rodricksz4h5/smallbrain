"""src/train.py = organisers' train_sft.py + our prompt, length-grouped batches, all-linear LoRA, wall-clock stop."""
import os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s=open(f"{R}/starter_kit/small_brain_big_reasoning_starter_kit/train_sft.py",encoding="utf-8").read()
def sub(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
i=s.index('SYSTEM = (');j=s.index('def build_prompt')
s=s[:i]+'''SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step with brief working, "
          "then finish with a final line of the form 'ANSWER: <answer>'.")


'''+s[j:]
sub('rows = [json.loads(l) for l in open(args.train)]','rows = [json.loads(l) for l in open(args.train, encoding="utf-8")]')
sub('random.Random(0).shuffle(rows)','random.Random(args.seed).shuffle(rows)')
sub('ap.add_argument("--bf16"','ap.add_argument("--seed", type=int, default=0)\n    ap.add_argument("--targets", default="")\n    ap.add_argument("--max-hours", type=float, default=0, help="stop cleanly after this long")\n    ap.add_argument("--bf16"')
sub('    lens = [e["length"] for e in enc]\n','''    # batches of similar length: shuffle, sort inside big chunks, then shuffle the batches
    rng, bs, out_ = random.Random(args.seed + 1), args.micro_bs, []
    enc = [e for e in enc if e["length"] < args.max_len]          # never train on a cut-off solution
    for c in range(0, len(enc), bs * 64):
        ch = sorted(enc[c:c + bs * 64], key=lambda e: e["length"])
        b_ = [ch[k:k + bs] for k in range(0, len(ch), bs)]
        rng.shuffle(b_)
        out_ += [e for b in b_ for e in b]
    enc = out_
    lens = [e["length"] for e in enc]
''')
sub('        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))','        target_modules=args.targets.split(",") if "," in args.targets else (args.targets or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])))')
sub('    trainer = Trainer(model=model,','''    class SeqTrainer(Trainer):                                    # keep our length-grouped order
        def _get_train_sampler(self, *a, **k):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    class Clock(transformers.TrainerCallback):
        def on_step_end(self, a, state, control, **k):
            if args.max_hours and time.time() - t_start > args.max_hours * 3600:
                control.should_training_stop = True
    trainer = SeqTrainer(callbacks=[Clock()], model=model,''')
open(f"{R}/src/train.py","w",encoding="utf-8",newline="\n").write(s);compile(s,"train","exec");print("train.py ok")
