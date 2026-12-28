# Report (DRAFT, limit 4 pages)

## 1. Approach
TODO after the final model is chosen.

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

Training only on the given types with short solutions raised harder accuracy but cut unseen accuracy by about half. Adding teacher solutions over 44 types reversed this. The two sets also differ in size and in how coding and calendar solutions are written, so the gain cannot be credited to variety alone.

Round 2B against round 1: S rises by 0.046 (95% bootstrap interval 0.016 to 0.074, resampling puzzles within each type); 152 puzzles are gained and 103 lost. Round 2B against 2A: +0.028 (interval -0.001 to 0.058), so the choice of settings is less certain. Each setting was trained once, so variation between training runs is not measured. We also chose models on this probe, so the score of the chosen model may be slightly optimistic.

Taking the best of the round 1, 2A and 2B answers for every puzzle would give S = 0.657. No method can pick the right answer every time, but this shows that different attempts solve different puzzles, which is the reason for testing voting.

TODO: round 3 (more puzzle types against the public worked solutions); voting; final-answer call.

## 6. Error analysis
Round 2B (to be replaced with the final model):
- **Unfinished answers.** 147 of 1,120 puzzles have no answer: 134 reach the 1,024-token limit and 13 are stopped by the loop detector (round 1: 118 and 35). Accuracy on answered puzzles is .698 seen, .403 harder and .646 unseen.
- **Where the limit hurts.** Tournament (26 of 40), ranking (17), seen scheduling (16), matrix (12) and coding (11 seen, 11 harder).
- **Weakest types.** Missing-operator puzzles (.05), harder coding (.175), ranking (.20), harder arithmetic and calendar (.225 each).
- **Strongest types.** Harder direction (1.00), syllogisms (.975), balance (.875).
- **Cause seen in wrong answers.** We read 8 wrong answers on harder puzzles. In the coding examples, the model applied the one rule our worked solutions taught (shifts that grow by a fixed step) to codes that follow another rule. In one of the two calendar examples it counted days one by one and lost track of the month; in the other it assumed a wrong weekday for the 1st. Our generated solutions did not cover those question styles, so round 3 tests adding the public worked solutions, which do.

## 7. Compute
All training ran on free Kaggle Tesla T4 GPUs, one GPU per model.

| Run | GPU hours |
|---|---|
| First trial, Qwen3-1.7B and Qwen3.5-2B (training only) | 0.32 and 0.63 |
| Round 1, Qwen3-1.7B | 0.73 |
| Round 1, Qwen3.5-2B | 1.39 |
| Round 2A | 1.80 |
| Round 2B | 3.50 |

TODO: teacher data (Kaggle, and one free Colab T4), round 3, evaluation and inference time.
