# exp03: AMI dialogue acts, class-weighted cross-entropy

## Question
Does weighting the loss toward rare classes raise val `macro_f1_15`? AMI's classes range from `inf` (30.1% of train) to `be.neg` (69 train acts, 0.1%). Plain cross-entropy optimizes accuracy, but macro-F1 counts every class equally.

## Setup (change vs the adopted exp01 / exp02 run)
- **Same:** `ami_v1` data, `--labels ami_da`.
  - DeBERTa-v3-base, lr 1e-5, 3 epochs, batch 32, warmup 10%, weight decay 0.01, clipping 1.0.
  - fp16 + fused AdamW, markers `[T] … [/T]`.
  - The best epoch is chosen by val `macro_f1_15`.
- **k = 0**, from exp02's decision rule (k = 3 gained +0.007, below the seed std 0.0075). Compared with exp01: 0.4953 ± 0.0075.
- **Changed:** `--class-weight-power 0.5`.
  - Each class's loss is weighted by (1 / its train count) ** 0.5, scaled so the mean weight over the training examples is 1 (`smi.models.model.inverse_frequency_weights`).
  - PyTorch's weighted mean: a batch's loss is sum(w_y · loss) / sum(w_y).
- **Why power 0.5, not 1:** full inverse frequency gives `be.neg` 75× and `el.und` 40× the average weight, with only 69 and 129 train acts. That risks overfitting those few examples. The square root keeps the range at 0.56 (`inf`) to 10.4 (`be.neg`):

  | | `inf` | `ass` | `bck` | `fra` | `stl` | `sug` | `el.inf` | `und` | `el.ass` | `oth` | `be.pos` | `off` | `el.sug` | `el.und` | `be.neg` |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | train acts | 23,358 | 14,760 | 8,720 | 6,978 | 6,005 | 6,607 | 2,907 | 1,729 | 1,639 | 1,583 | 1,563 | 1,031 | 517 | 129 | 69 |
  | weight | 0.56 | 0.71 | 0.92 | 1.03 | 1.11 | 1.06 | 1.60 | 2.07 | 2.13 | 2.17 | 2.18 | 2.69 | 3.79 | 7.59 | 10.38 |

- **Seeds:** 42, 43, 44.

## How it was run
- **Notebook:** `notebooks/kaggle_d1_exp03_ami_class_weights.ipynb` (Kaggle, GPU T4 × 2, two runs at a time). Branch `D1/ami-dialogue-acts`, commit: _fill in from the `git log` line of the "Code and packages" cell_.
- **Command per seed:** `CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=src python scripts/trial_run.py --mode flat --labels ami_da --seeds <seed> --lr 1e-5 --epochs 3 --past-k 0 --future-k 0 --class-weight-power 0.5 --name d1_exp03_k0_cw --data-root <DATA_ROOT> --model microsoft/deberta-v3-base --out-dir /kaggle/working/runs`
- **Run folders:** `d1_exp03_k0_cw_seed42`, `d1_exp03_k0_cw_seed43`, `d1_exp03_k0_cw_seed44`.
- **Expected time:** as exp01, ~17 min per run, ~40 min for the notebook.

## Decision rule
Written before the runs. Class weighting is adopted if:
- its mean `macro_f1_15` beats exp01 by more than the larger of the two seed standard deviations;
- and at least 2 of the 3 seeds improve.

Accuracy is reported next to it, but it doesn't decide: a drop in accuracy is the expected cost.

## Result
_pending_

## Conclusion
_pending_
