# Small Brain, Big Reasoning: learning from its own right and wrong attempts

**Team BlindSpot** · Innov-AI-tion 2027

**Result.** The text part of Qwen3.5-2B (1,881,825,088 parameters), fine-tuned in three stages and answering by majority vote, scores **S = 0.707** (seen .832, harder .545, unseen .760) on 1,988 puzzles that we kept for final comparisons. That run took 90 minutes on an NVIDIA L4, the same GPU generation as the organisers' RTX 4000 Ada. The untrained Qwen3-1.7B scores 0.28 on our probe.

## 1. Approach
1. **Measure transfer first.** Before training we built a 1,120-puzzle probe: 320 seen-type puzzles, 320 above level 3, and 480 from 12 types that never enter training. A change was kept only if S = seen^0.3 x harder^0.3 x unseen^0.4 rose with no split falling by more than 0.03.
2. **Varied, short reasoning.** Stage 1 (LoRA, rank 16, rate 1e-4, 2 epochs) trains on 13,593 solutions over 44 puzzle types: 8,972 from Qwen3.5-4B, kept only if the answer was correct (shortest one per puzzle), and 4,621 written by our own code for puzzles above level 3. The code writes each deduction, tries a case and rules it out.
3. **Learning from its own attempts.** In stages 2 and 3 the model answers thousands of new practice puzzles 8 times each. Where it is right only sometimes, we pair a right and a wrong attempt at the *same* puzzle and train with a preference loss (beta 0.1) plus cross-entropy on the right attempt (rate 5e-5, 1 epoch). This targets consistency, which is what voting needs.
4. **Voting inside the time limit.** The model answers once greedily, then with sampling (temperature 0.6, top-p 0.95) until a 90-minute cut-off. The most frequent `ANSWER:` line wins.
5. **Time goes where the model is unsure.** After 2 attempts, puzzles whose own answers agree stop. The others continue until the top answer leads by 2 votes, later by 3. Code compares only the model's answers; it never reads or solves a puzzle.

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
- On the probe, round 5 beat round 4A by only .012 at 10 attempts (95% bootstrap interval -.015 to .037). On the final puzzles it won by **.033** (.012 to .053; 6 attempts each), so we chose it.

![Score by number of attempts](figures/votes.png)

**Spending attempts where they matter.** Replaying saved attempts showed the same work is worth more when settled puzzles stop early. Final puzzles, round 5 model:

| Method and GPU | S | Seen | Harder | Unseen | Minutes | Tokens per puzzle |
|---|---|---|---|---|---|---|
| Equal rounds, T4 | .674 | .821 | .503 | .723 | 87 | 3,097 |
| Adaptive, T4 | .674 | .813 | .502 | .730 | 65 | 2,094 |
| **Adaptive, L4 (submitted)** | **.707** | .832 | .545 | .760 | 90 | 5,951 |

On the T4, adaptive attempts reach the same score with a third fewer tokens. We did not run equal rounds on the L4, so part of its gain comes from the faster GPU. In replays at equal time, adaptive attempts added .007 to .031.

**A useful failure (round 6).** Practice answers showed styles the model almost never solved, such as word sums and decoding. We wrote 2,310 compact worked solutions with a fixed method. The model then used the method, but at 6 attempts S fell from .684 to .644, and seen coding from 27 to 11 of 40. It made slips such as S = 15 instead of 19. Our earlier style wrote every small step ("S=19, 23-19=4"); the new one listed only results. Round 3B, with the compact public solutions, lost harder coding in the same way (7 to 0 of 40). For a model this small, a correct and short solution is not enough: each small step must be written.

**Round 7: a tie.** We then wrote 1,020 lessons with every step shown and added 565 solutions by Qwen3.6-35B-A3B to puzzles the model had never solved. At 10 attempts S was .693 against .694 for round 5. Harder calendar rose from 11 to 15 of 40, but harder coding fell from 12 to 8: faced with a rule it does not know, the model still guesses until it runs out of space. Taught rules did not transfer to new rules. We kept round 5.

**Also tried.** A second call that asks an unfinished puzzle for its final answer added .001 with 5 votes, so we left it out. Weighting votes by length changed S by -.013 to +.007 on average over six models, so we kept plain majority.

## 3. Error analysis (final run: 1,988 puzzles, L4, 8.6 attempts on average, 24 at most)
- **Agreement predicts correctness.** When the top answer leads by 3 or more votes (80% of puzzles), it is right 82% of the time; with a lead of 1, 35%.
- **Right but outvoted.** Some attempt is right far more often than the vote: harder scheduling .82 against .24, calendar .70 against .34, seating .90 against .64. This is the largest remaining gain.
- **More attempts help coding most.** Harder coding rose from .36 to .56, because most of its attempts (79% in the T4 run) reach 1,024 tokens without an answer. 42 puzzles still get none.
- **Weakest unseen types.** Ranking (.09) and missing-operator puzzles (.37).
- **Strongest.** Syllogisms (1.00), seen direction (.99), grid paths and balance (.98), harder direction (.97).

## 4. Reliability on the target server
- On newer GPUs, vLLM's default sampler compiles code at run time and crashed without a CUDA compiler. The T4 never showed this. We turn it off, and the script then ran on an A10G and an L4 (the same generation as the RTX 4000 Ada).
- vLLM runs in its own process. If it fails, it is retried with simple settings; after that, plain transformers takes over. Tests cover a crash, a hang and a stop midway.
- The time limit held in every full-size run and in replays with a simulated clock. On the L4 the last attempts ended after 89 of the allowed 120 minutes.

## 5. Data, models and compute
**Data:** the organisers' `train.jsonl`; our generators (39 extra puzzle types and harder versions of the given ones); reasoning-gym (Apache-2.0). **Models:** Qwen3.5-2B (base) and Qwen3.5-4B (teacher), both Apache-2.0. A larger teacher, Qwen3.6-35B-A3B (Apache-2.0), was used only in round 7, which is not part of the final model. Scripts confirm that no probe question and no unseen probe type is in any training file. Code and text were written with the help of an AI assistant.

| Part of the final model | Hardware | GPU hours |
|---|---|---|
| Teacher solutions, stage 1 | 2 x T4 (Kaggle) | about 5 |
| Stage 1 training | T4 (Kaggle) | 3.50 |
| Practice answers, stages 2 and 3 | 3 x A100 (Modal) | about 3 |
| Stage 2 and stage 3 training | A100 (Modal) | 0.82 + 0.55 |

Stage 2 training needs about 6 GB of GPU memory, so it fits a free Kaggle T4. Experiments that are not part of the final model: about 18 more training hours (first trials, rounds 1, 2A, 3, 4B, 6, 7), more teacher data, and voting tests, on Kaggle, one free Colab T4 and Modal (about 35 US dollars, 30 of them free credit).

## 6. Limits
Our tests are our own idea of "harder" and "unseen"; the hidden test may differ. The final puzzles share their 12 unseen types with the probe we used for decisions, and we used them twice: to choose the model and to confirm the adaptive attempts. Each setting was trained once. The clearest next step is a better way to pick among attempts, using only the model.
