# Training logs

The submitted weights come from four training runs. Each folder has `train_config.json` (hyperparameters, base model, data, seed), `log_history.jsonl` (loss and learning rate) and `run_summary.json` (hardware, GPU hours, SHA-256 of that run's own adapter).

| Stage | Folder | Data | Hardware | GPU hours | Steps | Seed |
|---|---|---|---|---|---|---|
| 1 | `round2_r2b` | `data/sft_r2.jsonl` | Tesla T4 (Kaggle) | 3.50 | 1,700 | 0 |
| 2 | `round4_r4a` | `data/pairs_r4.jsonl` | A100 (Modal) | 0.82 | 650 | 0 |
| 3 | `round5_r5a` | `data/pairs_r5.jsonl` | A100 (Modal) | 0.55 | 376 | 0 |
| 4 | `round8_r8a` | `data/pairs_r8.jsonl` | A100 (Modal) | 0.34 | 201 | 0 |

The submitted adapter is the sum of these four (`src/average_adapters.py --sum`).

| Final weights | SHA-256 |
|---|---|
| `base/model.safetensors` | `42ea897f479a1f3b7f73b828c4c88ceeae31b49bd6f7c93837b139a5ce4d2064` |
| `adapter/adapter_model.safetensors` | `8236aaf6f4b9685690d12f00f68fed476578214410e90fa66a86f6ab0ad70f5e` |

`final_l4_r8a` is the full run of the submitted weights (0.730 on our 1,988 final puzzles). The other folders are experiments described in the report.
