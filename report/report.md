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
TODO: gold-only against gold + harder; + varied types; voting.

## 6. Error analysis
TODO

## 7. Compute
TODO: hardware and GPU hours per run.
