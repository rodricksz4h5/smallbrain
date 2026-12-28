"""Second step after make_train.py: memory-bounded loss (answer tokens only, in checkpointed blocks). Same loss value, far less memory."""
import os
p=os.path.join(os.path.dirname(os.path.abspath(__file__)),"train.py");s=open(p,encoding="utf-8").read()
def sub(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
sub('''            return torch.utils.data.SequentialSampler(self.train_dataset)
''','''            return torch.utils.data.SequentialSampler(self.train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            """Cross-entropy on answer tokens only, in checkpointed blocks: full-sequence logits do not fit on a T4."""
            base = self.accelerator.unwrap_model(model).get_base_model()
            labels = inputs["labels"][:, 1:]
            dev = labels.device.type
            with torch.autocast(dev, dtype=torch.bfloat16 if args.bf16 else torch.float16, enabled=dev == "cuda"):
                h = base.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False).last_hidden_state
                keep = labels != -100
                h, y = h[:, :-1][keep], labels[keep]

                def block(a, b):
                    return torch.nn.functional.cross_entropy(base.lm_head(a).float(), b, reduction="sum")
                loss = sum(torch.utils.checkpoint.checkpoint(block, h[i:i + 512], y[i:i + 512], use_reentrant=False)
                           for i in range(0, len(y), 512))
            return loss / (num_items_in_batch if num_items_in_batch is not None else len(y))
''')
sub("\nimport torch\n","\nimport torch\nimport torch.utils.checkpoint\n")
sub("    out = trainer.train()\n","    trainer.model_accepts_loss_kwargs = True                      # our loss is already divided by the tokens in the whole step\n    out = trainer.train()\n    print(\"peak GPU memory GiB:\", round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0)\n")
sub('ap.add_argument("--micro-bs", type=int, default=8)','ap.add_argument("--micro-bs", type=int, default=4)')
sub('ap.add_argument("--grad-accum", type=int, default=2)','ap.add_argument("--grad-accum", type=int, default=4)')
sub("    model = get_peft_model(model, LoraConfig(","    torch.manual_seed(args.seed)                                  # LoRA starting weights must be reproducible\n    model = get_peft_model(model, LoraConfig(")
open(p,"w",encoding="utf-8",newline="\n").write(s);compile(s,p,"exec");print("patched")
