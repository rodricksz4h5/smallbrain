# Small Brain, Big Reasoning: learning from its own right and wrong attempts

**[TEAM NAME], [NAME]** · Innov-AI-tion 2027

**Result.** The text part of Qwen3.5-2B (1,881,825,088 parameters), fine-tuned in three stages and answering by majority vote, scores **S = 0.674** (seen .821, harder .503, unseen .723) on 1,988 fresh puzzles that we used only for the final comparison. The untrained Qwen3-1.7B scores 0.28 on our probe. The full run took 87 minutes on one T4 with the organisers' package versions.

## 1. Approach
1. **Measure transfer first.** Before training we built a 1,120-puzzle probe: 320 seen-type puzzles, 320 above level 3, and 480 from 12 types that never enter training. A change was kept only if S = seen^0.3 x harder^0.3 x unseen^0.4 rose with no split falling by more than 0.03.
2. **Varied, short reasoning.** Stage 1 (LoRA, rank 16, rate 1e-4, 2 epochs) trains on 13,593 solutions over 44 puzzle types: 8,972 from Qwen3.5-4B, kept only if the answer was correct (shortest one per puzzle), and 4,621 written by our own code for puzzles above level 3. The code writes each deduction, tries a case and rules it out.
3. **Learning from its own attempts.** In stages 2 and 3 the model answers thousands of new practice puzzles 8 times each. Where it is right only sometimes, we pair a right and a wrong attempt at the *same* puzzle and train with a preference loss (beta 0.1) plus cross-entropy on the right attempt (rate 5e-5, 1 epoch). This targets consistency, which is what voting needs.
4. **Voting inside the time limit.** The model answers once greedily, then in full sampled rounds (temperature 0.6, top-p 0.95) until a 90-minute cut-off. The most frequent `ANSWER:` line wins. No code reads or solves a puzzle.

| Stage | Data | S, one answer | S, 8 attempts |
|---|---|---|---|
| 1 (round 2B) | 13,593 solutions | .495 | .598 |
| 2 (round 4A) | 11,352 practice puzzles, 9,790 pairs | .532 | .675 |
| **3 (round 5, final)** | 7,746 practice puzzles, 5,371 pairs | **.579** | **.693** |

## 2. Ablations (our probe)
**What to train on** (one greedy answer; each setting trained once):

| Model and data | S | Seen | Harder | Unseen |
|---|---|---|---|---|
| Qwen3-1.7B, untrained, organisers' prompt | .282 | .328 | .128 | .456 |
| Qwen3.5-2B, untrained | .255 | .281 | .172 | .319 |
| Qwen3.5-2B, 4,000 puzzles, given types only | .240 | .466 | .266 | .135 |
| Qwen3-1.7B, 10,044 mixed (round 1) | .379 | .403 | .284 | .448 |
| Qwen3.5-2B, 10,044 mixed (round 1) | .453 | .519 | .331 | .519 |
| Round 2A: 13,593 mixed, rate 2e-4, rank 32, 1 epoch | .471 | .559 | .366 | .500 |
| **Round 2B: same data, rate 1e-4, rank 16, 2 epochs** | **.499** | .606 | .378 | .531 |
| Round 3A: 22,729 mixed, 63 types | .477 | .553 | .388 | .498 |
| Round 3B: 21,571, with public worked solutions | .468 | .622 | .316 | .508 |

Training on the given types alone raised seen accuracy but cut unseen accuracy by more than half. Mixed data reversed this. More data of the same kind (round 3) did not help further.

**Learning from own attempts, with voting:**

| Model | 1 | 4 | 8 | 16 | All rounds |
|---|---|---|---|---|---|
| Round 2B | .495 | .560 | .598 | .619 | .626 (24) |
| Average of rounds 2B, 3A, 3B (weights) | .496 | .567 | .600 | .623 | .642 (25) |
| Round 4B, rate 1e-4 | .530 | .612 | .658 | .682 | .687 (19) |
| Round 4A, rate 5e-5 | .532 | .631 | .675 | .704 | .715 (19) |
| Round 5 | .579 | .663 | .693 | | .694 (10) |

- Unseen accuracy with voting rose from .740 to .800 in round 4A, although those types were not practised.
- On the probe, round 5 beat round 4A by only .012 at 10 attempts (95% bootstrap interval -.015 to .037). On the fresh test it won by **.033** (.012 to .053; 6 attempts each), so we chose it.

![Score by number of attempts](figures/votes.png)

**A useful failure (round 6).** Practice answers showed styles the model almost never solved, such as word sums and decoding. We wrote 2,310 compact worked solutions with a fixed method. The model then used the method, but at 6 attempts S fell from .684 to .644, and seen coding from 27 to 11 of 40. It made slips such as S = 15 instead of 19. Our earlier style wrote every small step ("S=19, 23-19=4"); the new one listed only results. Round 3B, with the compact public solutions, lost harder coding in the same way (7 to 0 of 40). For a model this small, a correct and short solution is not enough: each small step must be written.

**Also tried.** A second call that asks an unfinished puzzle for its final answer added .001 with 5 votes, so we left it out. Weighting votes by length changed S by -.013 to +.007 on average over six models, so we kept plain majority.

## 3. Error analysis (final model, 1,988 fresh puzzles, 6 attempts)
- **Agreement predicts correctness.** When all 6 attempts agree, the answer is right 96% of the time; with 4 votes, 72%; with 2, 47%.
- **Right but outvoted.** Some attempt is right far more often than the vote: harder arithmetic .74 against .46, blood relations .70 against .47, scheduling .53 against .25.
- **Out of space.** 23% of attempts reach 1,024 tokens. The worst are harder coding (79%) and ranking (68%). 98 puzzles get no answer.
- **Never learned.** Harder coding (.36) has a right attempt on only .39 of puzzles, so more votes cannot fix it. Ranking (.02) and missing-operator puzzles (.28) are the weakest unseen types.
- **Strongest.** Syllogisms and balance (1.00), seen direction (.99), harder direction (.96), grid paths (.93).

## 4. Reliability on the target server
- On newer GPUs, vLLM's default sampler compiles code at run time and crashed without a CUDA compiler. The T4 never showed this. We turn it off, and the script then ran on an A10G and an L4 (the same generation as the RTX 4000 Ada).
- vLLM runs in its own process. If it fails, it is retried with simple settings; after that, plain transformers takes over. Tests cover a crash, a hang and a stop midway.
- Speed for 1,988 puzzles on a T4: 6 rounds, 87 minutes, about 3,100 generated tokens per puzzle. From L4 timings on 1,120 puzzles we expect about 11 rounds there.

## 5. Data, models and compute
**Data:** the organisers' `train.jsonl`; our generators (39 extra puzzle types and harder versions of the given ones); reasoning-gym (Apache-2.0). **Models:** Qwen3.5-2B (base) and Qwen3.5-4B (teacher), both Apache-2.0. A larger teacher, Qwen3.6-35B-A3B, was run on 1,631 puzzles, but its solutions were not used for training. Scripts confirm that no probe question and no unseen probe type is in any training file. Code and text were written with the help of an AI assistant.

| Part of the final model | Hardware | GPU hours |
|---|---|---|
| Teacher solutions, stage 1 | 2 x T4 (Kaggle) | about 5 |
| Stage 1 training | T4 (Kaggle) | 3.50 |
| Practice answers, stages 2 and 3 | 3 x A100 (Modal) | about 3 |
| Stage 2 and stage 3 training | A100 (Modal) | 0.82 + 0.55 |

Stage 2 training needs about 6 GB of GPU memory, so it fits a free Kaggle T4. Experiments that are not part of the final model: about 17 more training hours (first trials, rounds 1, 2A, 3, 4B, 6), more teacher data, and voting tests, on Kaggle, one free Colab T4 and Modal (about 30 US dollars of free credit in total).

## 6. Limits
Our tests are our own idea of "harder" and "unseen"; the hidden test may differ. The fresh test shares its 12 unseen types with the probe we used for decisions. Each setting was trained once. The clearest next step is a better way to pick among attempts, using only the model.
