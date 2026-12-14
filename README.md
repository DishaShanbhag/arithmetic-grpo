# Teaching Qwen2.5-0.5B arithmetic with LoRA, SFT and GRPO

NYU Tandon Deep Learning, Fall 2026, Project 2. Author: Disha Shanbhag.

The base model is Qwen2.5-0.5B-Instruct, kept frozen. We trained a LoRA adapter with at most 1M trainable parameters, using a short SFT warm start and then GRPO, so that the model does integer arithmetic step by step and ends with a `FINAL:` line. Inference uses a single greedy completion, at most 128 new tokens, with one fixed prompt.

## Final result

| | Final model (Recipe 4) |
|---|---|
| Kaggle private (420 questions) | **0.99761** |
| Kaggle public (180 questions) | 0.98888 |
| Validation accuracy, overall | **0.990** (297/300) |
| Validation by difficulty | easy 0.99, medium 1.00, hard 0.98 |
| Trainable parameters | 999,168 |
| LoRA | rank 1 on q/k/v/o, rank 2 on gate/up/down, rank 3 on the MLP of layers 13 and 17; alpha 32; all 24 layers |
| GPU | NVIDIA L4 (Google Colab) |
| Training time | SFT 3 epochs (11.3 min logged for the 6-epoch run, so about 6 min); GRPO 114 steps, about 60 min |

Validation accuracy is from `final/infer.py` (float32, greedy), file `final/val_preds.csv`.

### Base model, supplied baseline and final method (validation, 300 questions)

| Model | Trainable params | Overall | Easy | Medium | Hard |
|---|---|---|---|---|---|
| Frozen base model (no adapter) | 0 | 0.390 | 0.26 | 0.09 | 0.82 |
| Supplied GRPO baseline (q/v rank 8, starter reward) | 540,672 | 0.960 | 1.00 | 1.00 | 0.88 |
| Recipe 4, SFT only | 999,168 | 0.977 | 0.99 | 1.00 | 0.94 |
| **Recipe 4, SFT + GRPO (final)** | 999,168 | **0.990** | 0.99 | 1.00 | 0.98 |

Numbers come from `outputs/results.json` (base and baseline) and `outputs/iter4/` (Recipe 4). The SFT-only row is the bfloat16 evaluation during SFT (`outputs/iter4/sft/sel_epoch3.csv`).

![Validation accuracy by difficulty](results/main_comparison.png)

### GRPO's contribution

Model selection used 600 held-out questions: the 300 validation questions plus a 300-question dev split held out from training (`outputs/iter3a/dev.csv`, 50 per question type). Training never saw them.

| Recipe 4 | Wrong of 600 (greedy) | `a * b - c` accuracy |
|---|---|---|
| SFT only (epoch 3) | 9 | 0.92 |
| After GRPO (step 60, selected) | 2 | 0.98 |

The SFT model's main remaining error was using the new subtraction order when the second partial product is smaller than `c` (for example `49 - 65 = -16`). GRPO removed most of these.

![Recipe 4 GRPO training reward and held-out errors](results/recipe4_grpo_training.png)

Left: mean GRPO reward per step. Right: greedy wrong answers on the 600 held-out questions at each saved checkpoint; step 60 was selected.

### Controlled variations

**SFT data source.** Same SFT and GRPO settings; only the `a * b - c` training solutions differ:
- Recipe 4: written by 3a.
- 4c: written by a script for every training question.
- 4d: written by 3a, with script solutions only where 3a had none.

GRPO helped most when the SFT data was written by the model itself.

![GRPO's contribution by SFT data source](results/grpo_contribution_by_data_source.png)

**Number of SFT epochs.** Same data and settings, 3 vs 6 epochs. The 6-epoch schedule does not reach the 3-epoch result on `a * b - c` (0.89 vs 0.92).

![SFT epochs ablation](results/sft_epochs_ablation.png)

## The method in short

Every question is one of six forms: `a + b`, `a - b`, `a * b`, `a + b * c`, `(a - b) * c`, `a * b - c`. Almost all remaining errors were in `a * b - c` (2-digit times 2-digit minus 2-digit).

1. **Answer format.** One operation per line. Products are split into tens and ones on one line (`86 * 7 = 560 + 42 = 602`). A 2-digit number is subtracted from the last two digits only (`4012 - 25: 112 - 25 = 87, so 3987`). In Recipe 4, for `a * b - c`, `c` is taken off the second (small) partial product first, then the two parts are added:
   ```
   47 * 86 = 86 * 40 + 86 * 7
   86 * 40 = 3200 + 240 = 3440
   86 * 7 = 560 + 42 = 602
   602 - 25: 102 - 25 = 77, so 577
   3440 + 577 = 4017
   FINAL: 4017
   ```
   When the second partial product is smaller than `c`, the earlier order is kept (add first, then subtract).
2. **SFT data (training questions only).** An earlier adapter (3a) wrote worked solutions for the training questions. Fixed scaffolds forced the line format, and a solution was kept only if its `FINAL` matched the training label and every line had the expected structure. These are in `outputs/iter4/sft_data.jsonl`.
3. **SFT**, 3 epochs, fresh adapter, learning rate 2e-4.
4. **GRPO** (TRL 1.19, Dr. GRPO loss): G = 16 completions per question, 8 questions per step, learning rate 1e-5, KL beta 0.02 against a frozen copy of the SFT adapter.
   - Reward: 1.0 for a correct answer, 0.1 for valid format but wrong, 0 otherwise, minus 0.2 if any intermediate step is wrong.
   - Hard `a * b - c` questions are oversampled up to 3 times: when a borrow is needed, or when 3a sometimes got them wrong.
5. **Selection.** A checkpoint replaces the current best only if it is no worse on greedy validation and dev, and has at least 5 fewer wrong answers out of 2,400 sampled ones (4 samples per question at temperature 1.0). The public leaderboard was never used for selection.

All settings are in `final/config.json`; the seed is 42.

## Repository layout

```
final/        the submission: LoRA adapter, prompt and parser (arith_common.py), exact inference script (infer.py),
              submission.csv, val_preds.csv, completions, results.json, config.json
notebooks/    executed Colab notebooks, in the order the work was done (see below)
outputs/      everything the notebooks saved: results.json per run, SFT data, adapters of the main models,
              GRPO logs (trainer_state.json), per-question evaluations
results/      plots, and make_plots.py, which draws them from outputs/ (python results/make_plots.py)
```

## Reproduce the submission (inference only)

1. Install the pinned versions: `pip install -r requirements.txt`.
2. Run (the competition CSVs are in `outputs/data/`):

```bash
cd final
python infer.py --adapter adapter --questions ../outputs/data/test.csv --out submission.csv \
                --sample_submission ../outputs/data/sample_submission.csv
python infer.py --adapter adapter --questions ../outputs/data/validation.csv --out val_preds.csv   # prints accuracy overall and by difficulty
python infer.py --adapter none    --questions ../outputs/data/validation.csv --out base_val_preds.csv  # frozen base model
```

`infer.py` uses one greedy completion per question, at most 128 new tokens, the fixed prompt in `arith_common.py`, and the base model in float32. No arithmetic is computed outside the model.

## Retrain the final model

The notebooks were run on Google Colab with Drive mounted, using `PROJECT_DIR = /content/drive/MyDrive/project 2`.

1. Copy this repository's `outputs/` folder to `MyDrive/project 2/outputs/`.
2. Delete `outputs/iter4/` except `sft_data.jsonl`, so the runs start fresh.
3. Run `notebooks/08_recipe4_data_and_sft_3ep.ipynb`.
   - It finds `sft_data.jsonl`, skips data writing, and trains SFT for 3 epochs.
   - It then stops at its 0.95 gate. That's expected: SFT alone reaches 0.92 on `a * b - c`.
4. Run `notebooks/10_recipe4_grpo_FINAL.ipynb`.
   - It runs GRPO from `outputs/iter4/sft/epoch3`.
   - It then compares the two best checkpoints against 3a (`outputs/iter3a/final_adapter`, included) and writes `outputs/iter4/final_adapter` and `submission.csv`.

To rebuild everything from scratch, including the data written by earlier adapters, run the notebooks in this order: `02` (2c writes 3a's data) → `05` (3a) → `08` → `10`.

## Notebooks and what each one showed

Each row lists the held-out result (wrong of 600, greedy, validation + dev unless noted) and what it means.

| Notebook | Experiment | Held-out result | Outcome |
|---|---|---|---|
| 00 | Starter GRPO baseline; LoRA placement ablation (q/v rank 8 vs all modules rank 1); two-phase GRPO | val 0.96 | Baseline |
| 01 | 2b: self-written SFT data (STaR-style) + GRPO | | First SFT + GRPO pipeline |
| 02 | 2c: split subtraction into steps | public 0.978 | Improved |
| 03 | 2e: also split addition | val 0.993 SFT only, public 0.950 | Rejected: validation alone was misleading, so a dev split was added |
| 04 | 2f: inline products, no restatement line | more digit-copying errors | Rejected |
| 05 | 3a: new answer format, 999,168-param layout | 6 wrong, public 0.99444 | Strong baseline |
| 06 | Checkpoint averaging of 3a; 3b (3a writes its own data) | tie with 3a (39 vs 39 and 38 vs 39 sampled wrong) | Kept 3a |
| 07 | 3c: explicit borrow comparison; plus three checks (order, prompt, test shift) | SFT stalled at 0.77 on `a * b - c` | See below |
| 08 | Recipe 4 data + SFT 3 epochs | 9 wrong | Used for GRPO |
| 09 | Recipe 4 SFT 6 epochs | 11 wrong, `a * b - c` 0.89 | Not better than 3 epochs |
| **10** | **Recipe 4 GRPO (final)** | **2 wrong**, sampled 38 vs 44 for 3a | **Final**, private 0.99761 |
| 11 | 4c: script-written solutions for every hard training question | 6–7 wrong | Worse than model-written data |
| 12 | 4d: Recipe 4 data plus script solutions only where 3a had none | 5 wrong, fewest sampled errors (33) | Second final pick, public 0.98333 |

Notebook 07 also contains three checks:
- **Order check (`outputs/iter4_check/`):** untrained 3a, given correct product lines, makes 155 wrong out of 844 sampled answers in the Recipe 4 order, against 32 in its own order. SFT + GRPO taught the new order anyway.
- **Prompt screen (`outputs/iter3a_prompt/`):** editing only the prompt did not reduce errors.
- **Test shift:** the test set has more `a * b - c` questions with large factors. 3a's error rate is not higher on those (1.6% vs 3.8%).

## Rules compliance

- Only Qwen2.5-0.5B-Instruct is used; its weights are frozen. One LoRA adapter with 999,168 trainable parameters.
- Training uses only the provided training questions and labels.
  - Validation and the dev split are used only for evaluation and model selection.
  - Solutions written by earlier adapters are kept only if they match the training label.
  - The script-written solutions in the 4c and 4d ablations (notebooks 11 and 12) are for training questions only; the course staff approved this. The final model (Recipe 4) does not use them.
- Inference: a single greedy completion, at most 128 new tokens, a fixed prompt that depends only on the expression, and the fixed parser. No calculator, no ensembling, no reranking.

## References

- Qwen Team. Qwen2.5 Technical Report, 2024.
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022.
- Shao et al. DeepSeekMath (GRPO), 2024.
- Liu et al. Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO), 2025.
- Zelikman et al. STaR: Bootstrapping Reasoning With Reasoning, NeurIPS 2022.
- Hugging Face TRL (GRPOTrainer) and PEFT libraries.
