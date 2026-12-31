# Small Brain, Big Reasoning: submission

Qwen3.5-2B (text part, **1,881,825,088 parameters**), fine-tuned in four stages, answering each puzzle several times with a majority vote.
Score on 1,988 final puzzles of our own: **0.730** (seen .850, harder .588, unseen .766) in 80 minutes on one NVIDIA L4, the same GPU generation as the RTX 4000 Ada. (The demo video shows an earlier version with three stages and 0.674.)

Report: `report/report.pdf` · Demo video: https://www.youtube.com/watch?v=l26oBvvaTBo · Weights: https://www.kaggle.com/datasets/zrodricks/blindspot-smallbrain-final-weights/versions/2

## Models used
| Model | Role | Licence |
|---|---|---|
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), text part only | **The base model we fine-tune and submit** | Apache-2.0 |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Teacher for part of the stage 1 training data. Not used at inference | Apache-2.0 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Teacher in one experiment (round 7) that did not win. Not used for the submitted weights | Apache-2.0 |

## What is different
1. **It learns from its own right and wrong attempts.** The model tries each practice puzzle 8 times. We pair a right and a wrong attempt at the same puzzle, so it learns to be reliable.
2. **We measured transfer from the start.** 480 of our 1,120 test puzzles are types that never enter training.
3. **The time limit becomes accuracy.** Many quick attempts and a majority vote. Puzzles whose attempts already agree stop early, and the uncertain ones get the time.

## Setup
**Needs:** Linux, one NVIDIA GPU with 16 GB or more, about 10 GB of free disk space, Python 3.12 or newer (tested on 3.12 and 3.14). No internet is needed after setup.

```bash
# 1. code
git clone https://github.com/rodricksz4h5/smallbrain.git && cd smallbrain

# 2. environment
python -m venv .venv && source .venv/bin/activate
pip install -r submission/requirements.txt

# 3. weights: download the dataset from the weights link above and unzip it, so that you have
#    weights/base/model.safetensors  and  weights/adapter/adapter_model.safetensors
sha256sum weights/base/model.safetensors weights/adapter/adapter_model.safetensors   # compare with the table below
```
Tested versions: PyTorch 2.13, vLLM 0.32, transformers 5.19, peft 0.22. No `.env` file or secret key is needed.

## Run
```bash
python submission/solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```
The input has one JSON object per line with `id` and `question`. The output folder gets `predictions.csv` (id, answer), `generations.jsonl` (every attempt with its token count) and `run_info.json` (parameter count, weight hashes, time).

**How long it takes:** it keeps making attempts for up to 90 minutes. For a quick try, use a few puzzles, or set a shorter limit in seconds: `SB_VOTE_LIMIT_S=900 python submission/solve.py ...`
**If vLLM cannot start,** the script retries with simple settings and then continues with plain transformers, which is slower.

| Weight file | SHA-256 |
|---|---|
| `base/model.safetensors` | `42ea897f479a1f3b7f73b828c4c88ceeae31b49bd6f7c93837b139a5ce4d2064` |
| `adapter/adapter_model.safetensors` | `8236aaf6f4b9685690d12f00f68fed476578214410e90fa66a86f6ab0ad70f5e` |

## Layout
| Path | Purpose |
|---|---|
| `submission/solve.py` | Inference: the only file needed to reproduce predictions |
| `src/make_text_only.py` | Copies the text part of Qwen3.5-2B and checks that every tensor is unchanged |
| `src/average_adapters.py` | Adds or averages adapters of the same base |
| `src/train_pairs.py` | Stages 2 to 4: preference training on the model's own attempts |
| `data_gen/self_gen.py`, `build_pairs.py` | Practice answers, and pairs of a right and a wrong attempt |
| `src/train.py` | LoRA fine-tuning (based on the organisers' `train_sft.py`) |
| `data_gen/hard.py`, `hard2.py` | Puzzles above level 3 with worked solutions written by code |
| `data_gen/families.py` | 19 additional puzzle types |
| `data_gen/families2.py`, `teacher_r3.py` | 20 further types and the teacher run for round 3 |
| `data_gen/rg_pool.py` | Puzzles from reasoning-gym (Apache-2.0) |
| `data_gen/teacher.py` | Solutions from Qwen3.5-4B, kept only when the answer is correct |
| `data_gen/build_sft.py` | Builds the training set and removes any probe question |
| `bench/` | Our 1,120-puzzle probe and the fresh 1,988-puzzle final test |
| `tests/` | Independent re-solvers and flow tests |

## Reproduce training
The exact training files are in `data/`, so the final weights need only steps 1, 2, 4, 6 and 8, with their adapter sums. Hardware used: one Tesla T4 (Kaggle) for step 2, one A100 (Modal) for steps 4, 6 and 8. **A free Kaggle T4 is enough:** we ran the start of step 8 on a T4 with the packages below. It took about 37 seconds per step after a 6-minute start, and the losses matched our A100 run (step 10: 0.1053 against 0.1052). At that speed steps 4, 6 and 8 take about 7, 4 and 2 hours, plus 3.5 hours for step 2, which fits Kaggle's 30 free GPU hours per week. `logs/README.md` lists which log belongs to which step. Configurations, loss logs, GPU hours and weight hashes are in `logs/round2_r2b`, `logs/round4_r4a`, `logs/round5_r5a` and `logs/round8_r8a`. GPU training is not bit-for-bit repeatable, so a new run gives slightly different weights.
```
# 0. training packages (internet needed: the base model and two fast kernels are downloaded)
pip install -r requirements-train.txt

# 1. text-only base model, compared tensor by tensor with the original
python src/make_text_only.py downloads/ weights/base
export SB_PROMPT=prompts/train.json

# 2. stage 1: varied worked solutions (3.5 GPU hours on a T4)
python src/train.py --model weights/base --train data/sft_r2.jsonl --out runs/r2b --n 20000 --max-len 1400 --targets all-linear --lr 1e-4 --rank 16 --epochs 2

# 3. (optional, output is in data/pairs_r4.jsonl) practice answers and pairs
python src/merge_lora.py weights/base runs/r2b/adapter merged/r2b
python data_gen/self_gen.py data/pool_r4.jsonl self_r4.jsonl 5400 merged/r2b prompts/train.json KIT_DIR
python data_gen/build_pairs.py self_r4.jsonl data/pairs_r4.jsonl

# 4. stage 2: learn from its own right and wrong attempts, then add the two adapters
python src/merge_lora.py weights/base runs/r2b/adapter merged/r2b
python src/train_pairs.py --model merged/r2b --train data/pairs_r4.jsonl --out runs/r4a --lr 5e-5
python src/average_adapters.py --sum adapters/r4a runs/r2b/adapter runs/r4a/adapter

# 5. (optional, output is in data/pairs_r5.jsonl) the same as step 3 with adapters/r4a and data/pool_r5.jsonl

# 6. stage 3: the same step again
python src/merge_lora.py weights/base adapters/r4a merged/r4a
python src/train_pairs.py --model merged/r4a --train data/pairs_r5.jsonl --out runs/r5a --lr 5e-5
python src/average_adapters.py --sum adapters/r5a adapters/r4a runs/r5a/adapter

# 7. (optional, output is in data/pairs_r8.jsonl) the same as step 3 with adapters/r5a and data/pool_r7.jsonl

# 8. stage 4: once more, mostly on harder puzzles
python src/merge_lora.py weights/base adapters/r5a merged/r5a
python src/train_pairs.py --model merged/r5a --train data/pairs_r8.jsonl --out runs/r8a --lr 5e-5
python src/average_adapters.py --sum weights/adapter adapters/r5a runs/r8a/adapter
```
`data/sft_r2.jsonl` was made in three steps:
1. Puzzles: `python data_gen/hard.py 1000`, `python data_gen/redo.py 1200 coding calendar`, `python data_gen/hard2.py 1000`, `python data_gen/rg_pool.py`
2. Teacher solutions: `python data_gen/teacher.py ROOT OUT GPU 9000 Qwen3.5-4B`. It has a time limit and samples text, so a rerun gives similar, not identical, solutions.
3. Training file: `python data_gen/build_sft.py "teacher_*.jsonl" train.jsonl data/sft_r2.jsonl 0 900 600`

Practice puzzles: `data_gen/pool_r4.py` (set `ROUND=5` for stage 3 and `ROUND=7` for stage 4). `KIT_DIR` is the organisers' starter kit. Other experiments (rounds 1, 2A, 3, 4B, 6 and 7) are described in the report and `report/full_notes.md`, with logs in `logs/`.

## Parameter count
We use only the text part of Qwen3.5-2B: 1,881,825,088 parameters at inference, as counted by the starter kit's `n_params`. The vision part and the extra prediction head are not in our weights at all (`logs/base_weights.json` lists the comparison with the original download). The LoRA adapter is merged into the base weights before the model loads, so only one set of weights is used.

## How answers are produced
1. Every puzzle is sent to the model twice: once with greedy decoding, once with sampling (temperature 0.6, top-p 0.95). Each attempt has at most 1,024 new tokens.
2. Puzzles whose own answers agree are settled. The rest get more attempts, until the top answer leads by 2 votes; when few are left, by 3, and so on.
3. No new attempts start unless they should finish within 90 minutes of the start.
4. The most frequent `ANSWER:` line wins; ties go to the earliest attempt. All attempts are in `generations.jsonl`.
5. vLLM runs in its own process. If it fails or hangs, the script continues with transformers.

The code compares only the model's own answers. It never reads, parses or solves a puzzle.

## Methods we build on
LoRA (Hu et al., 2021), self-consistency voting (Wang et al., 2022), adaptive consistency (Aggarwal et al., 2023) and iterative reasoning preference optimisation (Pang et al., 2024). `src/train.py` and `submission/solve.py` extend the organisers' starter kit. What we added is in section 6 of the report.

## Data sources
- Organisers' `train.jsonl`
- Puzzles generated by the code in `data_gen/`
- reasoning-gym (Apache-2.0)
- Teacher solutions: Qwen3.5-4B (Apache-2.0)
