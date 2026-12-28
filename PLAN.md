# Small Brain, Big Reasoning: plan and decision rules
Goal: highest score we can reach without risking the safe score. There is always one valid, submittable version.

## Facts that drive the design
- Organisers' LoRA SFT on the gold solutions scores 0.213, below zero-shot 0.245: it hurts unseen types.
- Unseen has the largest weight (0.4), and the geometric mean punishes any weak split.
- Qwen3.5-2B is 2.274B in total, but its text part is 1.882B. Without vision/MTP weights it fits the 2.0B limit.
- dev / dev_unlabeled look like train; they say nothing about the unseen types.

## Ladder (each rung must beat the previous one on bench/probe.jsonl, or it is dropped)
| Rung | What | Risk |
|---|---|---|
| 0 | Best zero-shot base model + valid solve.py | none |
| 1 | Voting over several samples inside the time limit | low |
| 2 | Self-distillation: the model's OWN correct solutions on train + our new puzzle types, then LoRA SFT | low-medium |
| 3 | GRPO with exact answer rewards, starting from rung 2 | medium: GPU hours |

Gold template solutions are used only where the model rarely solves a puzzle itself.

## Decision rules
- bench 'unseen' types are never used for training, nor are close variants of them.
- Accept a rung only if the objective rises and no split drops by more than 0.03.
- 40 puzzles per family is noisy (about +/-0.03-0.05 per split): confirm close calls on a second seed.
- Final run target: under 80 of the 120 minutes on one T4.
- Do not repeatedly tune on the probe; keep a fresh seed for the final check.

## Open rule questions for the organisers
1. Does a text-only Qwen3.5-2B (1.88B loaded, vision/MTP removed from the uploaded weights) count as under 2.0B?
2. solve.py's header says only the first 1,024 tokens per puzzle are read; the PS says 1,024 per call with several samples allowed. Confirm the PS wins.
3. Is choosing the majority of the ANSWER lines in solve.py allowed as "voting"?
