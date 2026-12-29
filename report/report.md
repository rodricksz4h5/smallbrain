# Report (DRAFT, limit 4 pages)

## 1. Approach
We fine-tune the text part of Qwen3.5-2B (1,881,825,088 parameters) with LoRA and let it answer each puzzle several times. The most frequent answer wins. Three ideas carry most of the result:

1. **Measure transfer, not memory.** Before training we built a probe in which 480 of 1,120 puzzles come from 12 types that never enter the training data. It showed early that training only on the given types makes a model better at those types and worse at new ones.
2. **Short, checkable reasoning over many types.** The training set mixes two sources. Code-written solutions teach explicit search on harder puzzles: write each deduction, try a case, rule it out. Verified solutions from a larger open model add variety: we keep only those whose final answer is correct.
3. **Spend the time limit on independent attempts.** One vLLM round takes under 6 minutes on a T4, so many rounds fit in the 120 minutes. Voting was our largest single gain.

At inference no code reads, parses or solves a puzzle. The text goes to the model unchanged inside a fixed prompt, and code compares only the model's own `ANSWER:` lines.

## 2. How we measured
We built a 1,120-puzzle probe before training: 320 seen-type puzzles from the public dev set, 320 harder than level 3, and 480 across 12 types that are never trained on during validation. The objective is S = seen^0.3 x harder^0.3 x unseen^0.4. A change is kept only if S rises and no split falls by more than 0.03.

## 3. Results so far
Zero-shot, organisers' prompt, full probe:

| Model | S | Seen | Harder | Unseen |
|---|---|---|---|---|
| Qwen3-1.7B | 0.282 | .328 | .128 | .456 |
| Qwen3.5-2B (text only) | 0.253 | .306 | .184 | .279 |
| Qwen2.5-1.5B | 0.035 | | | |

Qwen3.5-2B hit the 1,024-token cap on 550 of 1,120 puzzles. On puzzles both models answered, it was more accurate on every split (.64/.46 seen, .50/.22 harder, .67/.63 unseen). This suggests its main weakness is not finishing within the limit, although puzzles that both models finish may be easier than average.

Prompt screen on a 280-puzzle subset (small sample, S):

| Model | Original | Brief | 3 worked examples |
|---|---|---|---|
| Qwen3-1.7B | 0.267 | 0.267 | 0.319 |
| Qwen3.5-2B | 0.253 | 0.249 | 0.265 |
| LFM3-1.7B | 0.141 | not run | 0.262 |

## 4. Training data
| Source | Round 2 | Round 3A | Round 3B |
|---|---|---|---|
| Teacher solutions (Qwen3.5-4B, answer checked) | 8,972 | 15,034 | 12,471 |
| Our code-written solutions, harder than level 3 | 4,621 | 7,695 | 4,622 |
| Public worked solutions, levels 2 and 3 | 0 | 0 | 4,478 |
| **Total (puzzle types)** | 13,593 (44) | 22,729 (63) | 21,571 (63) |

Teacher puzzles come from the public training set, from 39 puzzle types we wrote, and from reasoning-gym (Apache-2.0). For each puzzle we keep the shortest correct solution, because unfinished answers were the main weakness of the untrained model. No probe question and no unseen probe type is in any training file; a script checks this.

Harder puzzles are solved by a constraint tracer that writes each deduction, and that tries and rules out cases only when stuck.
Checks: 400 each of seating, scheduling, direction and calendar re-solved by separate code (all match); 1,000 blood-relation answers re-derived from the text (all match). Coding, series and arithmetic were checked for format and by reading samples only.

## 5. Ablations
Full probe (1,120 puzzles), greedy decoding, one run each:

| Model and training | S | Seen | Harder | Unseen |
|---|---|---|---|---|
| Qwen3-1.7B, untrained, 3 worked examples | 0.328 | .344 | .169 | .523 |
| Qwen3-1.7B, untrained, training prompt | 0.262 | .369 | .091 | .450 |
| Qwen3-1.7B, 4,000 given-type puzzles | 0.273 | .325 | .256 | .252 |
| Qwen3-1.7B, 10,044 mixed puzzles (round 1) | 0.379 | .403 | .284 | .448 |
| Qwen3.5-2B, untrained, training prompt | 0.255 | .281 | .172 | .319 |
| Qwen3.5-2B, 4,000 given-type puzzles | 0.240 | .466 | .266 | .135 |
| Qwen3.5-2B, 10,044 mixed puzzles (round 1): rate 1e-4, rank 16, 1 epoch | 0.453 | .519 | .331 | .519 |
| Qwen3.5-2B, 13,593 mixed puzzles (round 2A): rate 2e-4, rank 32, 1 epoch | 0.471 | .559 | .366 | .500 |
| **Qwen3.5-2B, 13,593 mixed puzzles (round 2B): rate 1e-4, rank 16, 2 epochs** | **0.499** | .606 | .378 | .531 |
| Qwen3.5-2B, 22,729 puzzles, 63 types (round 3A): settings of 2B | 0.477 | .553 | .388 | .498 |
| Qwen3.5-2B, 21,571 puzzles, with public solutions (round 3B): settings of 2B | 0.468 | .622 | .316 | .508 |

Training only on the given types with short solutions raised harder accuracy but cut unseen accuracy by about half. Adding teacher solutions over 44 types reversed this. The two sets also differ in size and in how coding and calendar solutions are written, so the gain cannot be credited to variety alone.

Round 2B against round 1: S rises by 0.046 (95% bootstrap interval 0.016 to 0.074, resampling puzzles within each type); 152 puzzles are gained and 103 lost. Round 2B against 2A: +0.028 (interval -0.001 to 0.058), so the choice of settings is less certain. Each setting was trained once, so variation between training runs is not measured. We also chose models on this probe, so the score of the chosen model may be slightly optimistic.

Taking the best of the round 1, 2A and 2B answers for every puzzle would give S = 0.657. No method can pick the right answer every time, but this shows that different attempts solve different puzzles, which is the reason for testing voting.

**Voting.** The model answers each puzzle once greedily and then with sampling (temperature 0.6, top-p 0.95). Code compares only the model's own ANSWER lines and keeps the most frequent one; ties go to the earliest.

| Model | One answer | Voting |
|---|---|---|
| Round 1 | 0.452 | 0.524 (5 attempts) |
| **Round 2B** | 0.495 | **0.601** (8 attempts: seen .709, harder .431, unseen .681) |

Mean score of round 2B by number of attempts (greedy plus random subsets of the 7 sampled rounds): 1: .495, 2: .521, 3: .545, 4: .558, 5: .578, 6: .583, 7: .598, 8: .601. The curve is still rising at 8, so the final entry runs as many rounds as fit before a 90-minute cut-off. The drawback is more generated tokens: about 3,050 per puzzle for 8 attempts against about 360 for one.

![Score by number of attempts](figures/votes.png)

A second call asking an unfinished puzzle for its final answer raised a single round 1 pass from 0.452 to 0.460, but with 5 votes only from 0.523 to 0.524. We left it out.

**Speed.** With the organisers' package versions (Python 3.14, PyTorch 2.13, vLLM 0.32, transformers 5.19) on one T4, one round over 1,120 puzzles takes about 340 s with vLLM, after about 8 to 9 minutes of start-up, against 2,048 s with transformers in an earlier test. On an NVIDIA L4, the same generation as the organisers' RTX 4000 Ada, start-up plus the first round took 492 s and later rounds about 245 s, so we expect about 11 rounds for 2,000 puzzles there. On newer GPUs vLLM's default sampler compiles code at run time and crashed without a CUDA compiler; the T4 never showed this. Our script turns that sampler off. If vLLM fails or hangs, the script falls back to transformers.

**Round 3 did not help single answers.** Adding 19 more puzzle types and more hard examples (3A) or public worked solutions (3B) gave 0.477 and 0.468 against 0.499 for round 2B. Public solutions raised seen accuracy to .622, the best of all runs, but lowered harder accuracy to .316; harder coding fell from 7 to 0 of 40. This matches the organisers' note that fine-tuning on the given data alone hurts transfer.

**More votes, and averaged models.** On a newer GPU (NVIDIA A10G) one round takes about 94 s, so 25 rounds fit in 50 minutes. Mean S by number of attempts:

| Model | 4 | 8 | 16 | 24 | All rounds: S (seen / harder / unseen) |
|---|---|---|---|---|---|
| Average of 2B, 3A, 3B | .567 | .600 | .623 | .641 | **0.642** (.734 / .463 / .742), 25 rounds |
| Average of 2A, 2B, 3A, 3B | .573 | .604 | .627 | .634 | 0.638 (.753 / .450 / .731), 25 rounds |
| Round 3A | .550 | .581 | .613 | .628 | 0.628 (.713 / .444 / .742), 25 rounds |
| Round 3B | .532 | .548 | .572 | .581 | 0.583 (.700 / .363 / .727), 28 rounds |
| Round 2B | .560 | .598 | .619 | .626 | 0.626 (.744 / .422 / .740), 24 rounds |

With 25 attempts, some attempt is right on far more puzzles (S would be .878 for the first row) than the vote selects.

**Round 4: learning from its own right and wrong attempts.** This gave the largest gain from training since round 1. Round 2B answered 11,352 new practice puzzles 8 times each: 32% were always right, 14% never, and 54% only sometimes. From the last group we built 9,790 pairs of a right and a wrong attempt at the same puzzle, plus 620 always-solved puzzles, and trained with a preference loss plus cross-entropy on the right attempt (`src/train_pairs.py`, beta 0.1, one epoch).

| Model, same probe | 1 (greedy) | 4 | 8 | 16 | All rounds: S (seen / harder / unseen) |
|---|---|---|---|---|---|
| Round 2B (start) | .495 | .560 | .598 | .619 | 0.626 (.744 / .422 / .740), 24 rounds |
| Round 4B, rate 1e-4 | .530 | .612 | .658 | .682 | 0.687 (.800 / .487 / .792), 19 rounds |
| **Round 4A, rate 5e-5** | .532 | .628 | .671 | .704 | **0.715** (.825 / .534 / .800), 19 rounds |

The unseen types were not in the practice pool, so their rise from .740 to .800 is transfer. A single answer improves less (.495 to .532) than the vote does (.598 to .671 at 8 attempts), as expected from training on puzzles the model solves only sometimes.

**Round 5: the same step again.** Round 4A practised on 7,746 new puzzles, which gave 5,371 pairs. At 10 attempts S rises from 0.683 (round 4A, mean over random subsets of its rounds) to 0.694 (95% bootstrap interval of the difference -0.015 to 0.037). The gain is larger with few attempts (1: .533 to .579; 4: .631 to .663) and shrinks with more, so the second repetition mostly makes single answers more reliable.

**Round 6: a negative result.** The practice answers of round 4A showed styles it almost never solves, such as word sums and decoding (1 to 2 of 8 right). We wrote 2,310 worked solutions with a fixed method; the 1,980 made from public puzzles all match the official answers. Trained on top of round 5, the model used the method but scored worse: at 6 attempts S fell from 0.684 to 0.644, and seen coding fell from 27 to 11 of 40. Its answers show why. Our solutions listed letter values and differences without writing each small step, and the model then makes slips such as S = 15 instead of 19. The earlier style, which writes "S=19, 23-19=4", is longer but more accurate. For a model of this size, a correct and short solution is not enough: every small step has to be on the page. Round 3B, trained on the compact public solutions, lost harder coding in the same way (7 to 0 of 40).

TODO: fresh final test.

![Score by project stage](figures/stages.png)

## 6. Error analysis
Round 2B (to be replaced with the final model):
- **Unfinished answers.** 147 of 1,120 puzzles have no answer: 134 reach the 1,024-token limit and 13 are stopped by the loop detector (round 1: 118 and 35). Accuracy on answered puzzles is .698 seen, .403 harder and .646 unseen.
- **Where the limit hurts.** Tournament (26 of 40), ranking (17), seen scheduling (16), matrix (12) and coding (11 seen, 11 harder).
- **Weakest types.** Missing-operator puzzles (.05), harder coding (.175), ranking (.20), harder arithmetic and calendar (.225 each).
- **Strongest types.** Harder direction (1.00), syllogisms (.975), balance (.875).
- **Cause seen in wrong answers.** We read 8 wrong answers on harder puzzles. In the coding examples, the model applied the one rule our worked solutions taught (shifts that grow by a fixed step) to codes that follow another rule. In one of the two calendar examples it counted days one by one and lost track of the month; in the other it assumed a wrong weekday for the 1st. Our generated solutions did not cover those question styles, so round 3 tests adding the public worked solutions, which do.

## 7. Compute
Rounds 1 to 3 ran on free Kaggle Tesla T4 GPUs, one GPU per model. Rounds 4 to 6 and most voting tests ran on Modal (A100, A10G, L4; about 30 US dollars of free credit). Round 4 used 5.8 GB of GPU memory in a trial, so it also fits a free Kaggle T4.

| Run | GPU hours |
|---|---|
| First trial, Qwen3-1.7B and Qwen3.5-2B (training only) | 0.32 and 0.63 |
| Round 1, Qwen3-1.7B | 0.73 |
| Round 1, Qwen3.5-2B | 1.39 |
| Round 2A | 1.80 |
| Round 2B | 3.50 |
| Round 3A, 3B | about 5.7 each |
| Round 4A, 4B (NVIDIA A100, Modal) | 0.82 each |
| Round 5, round 6 (A100) | about 0.5 each |

Teacher data took about 5 GPU hours for rounds 1 and 2 (two Kaggle T4s) and about 8 for round 3 (two Kaggle T4s and one free Colab T4).

TODO: final inference time.

## 8. Limits
- All scores here are from our own probe, not the hidden test. We also used the probe to choose between models and settings, so the final number may be optimistic.
- Our harder puzzles are our own idea of "harder than level 3"; the hidden split may differ.
- Voting helps only when the right answer is the most frequent one. For round 2B, 8 attempts contain a correct answer far more often (S would be .782) than the vote selects it (.601). A better way to choose, still using only the model, is the clearest next step.
