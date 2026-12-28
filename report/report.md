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
| **Qwen3.5-2B, 10,044 mixed puzzles (round 1)** | **0.453** | .519 | .331 | .519 |

Training only on the given types with short solutions raised harder accuracy but cut unseen accuracy by about half. Adding teacher solutions over 44 types reversed this. The two sets also differ in size and in how coding and calendar solutions are written, so the gain cannot be credited to variety alone.

TODO: round 2 settings; voting; final-answer call.

## 6. Error analysis
Round 1 Qwen3.5-2B leaves 153 of 1,120 puzzles unanswered: 118 reach the token limit and 35 are stopped by the loop detector. Accuracy on answered puzzles is .589 seen, .357 harder and .642 unseen.
TODO: extend for the final model.

## 7. Compute
TODO: hardware and GPU hours per run.
