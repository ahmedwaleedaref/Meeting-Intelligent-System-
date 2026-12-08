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
- **Notebook:** `notebooks/kaggle_d1_exp03_ami_class_weights.ipynb` (Kaggle, GPU T4 × 2, two runs at a time). Branch `D1/ami-dialogue-acts`, commit `9842948`. Memory check: peak 5.4 GB allocated, 5.8 GB reserved (as exp01).
- **Command per seed:** `CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=src python scripts/trial_run.py --mode flat --labels ami_da --seeds <seed> --lr 1e-5 --epochs 3 --past-k 0 --future-k 0 --class-weight-power 0.5 --name d1_exp03_k0_cw --data-root <DATA_ROOT> --model microsoft/deberta-v3-base --out-dir /kaggle/working/runs`
- **Run folders:** `d1_exp03_k0_cw_seed42`, `d1_exp03_k0_cw_seed43`, `d1_exp03_k0_cw_seed44`.
- **Expected time:** as exp01, ~17 min per run, ~40 min for the notebook.

## Decision rule
Written before the runs. Class weighting is adopted if:
- its mean `macro_f1_15` beats exp01 by more than the larger of the two seed standard deviations;
- and at least 2 of the 3 seeds improve.

Accuracy is reported next to it, but it doesn't decide: a drop in accuracy is the expected cost.

## Result
All 3 runs finished (Kaggle version 1 of `notebookbdb0e7435b`), with exit code 0 and 0 truncated train inputs. ~5.3 min per epoch, ~17 min per run, 40 min for the notebook (after ~40 min in Kaggle's queue). The printed weights match the table above.

| seed | exp01 (plain) | exp03 (weights) | difference | accuracy: exp01 → exp03 | val `macro_f1_15` per epoch | selected epoch |
|---|---|---|---|---|---|---|
| 42 | 0.5030 | 0.5256 | +0.023 | 0.6680 → 0.6477 | 0.478, 0.522, 0.526 | 3 |
| 43 | 0.4949 | 0.5247 | +0.030 | 0.6621 → 0.6492 | 0.493, 0.525, 0.522 | 2 |
| 44 | 0.4880 | 0.5234 | +0.035 | 0.6621 → 0.6475 | 0.472, 0.518, 0.523 | 3 |
| **mean ± std** | 0.4953 ± 0.0075 | **0.5246 ± 0.0011** | **+0.029** | 0.6641 → 0.6482 (−0.016) | | |

Per-class F1, mean over the 3 seeds:

| | `bck` | `stl` | `fra` | `inf` | `sug` | `ass` | `el.inf` | `el.sug` | `el.ass` | `el.und` | `off` | `und` | `be.pos` | `be.neg` | `oth` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exp01 | 0.686 | 0.672 | 0.770 | 0.744 | 0.597 | 0.589 | 0.659 | 0.285 | 0.524 | 0.000 | 0.613 | 0.183 | 0.688 | 0.000 | 0.419 |
| exp03 | 0.681 | 0.684 | 0.763 | 0.730 | 0.600 | 0.550 | 0.646 | 0.392 | 0.532 | **0.353** | 0.593 | 0.276 | 0.664 | 0.000 | 0.405 |
| difference | −0.005 | +0.012 | −0.007 | −0.014 | +0.003 | −0.039 | −0.013 | **+0.107** | +0.008 | **+0.353** | −0.020 | **+0.093** | −0.024 | 0 | −0.014 |

## Conclusion
- **Adopted.** +0.029 (0.4953 → 0.5246) is ~4× the larger seed std, and every seed improves (+0.023 to +0.035).
- **The gain comes from three rare classes:**
  - `el.und` 0 → 0.353: it is now found on every seed (std 0.025).
  - `el.sug` +0.107 and `und` +0.093.
  - Together about +0.037 of macro-F1.
- **The cost is spread over the frequent classes:** `ass` −0.039, `be.pos` −0.024, `off` −0.020, `inf` −0.014. Accuracy drops 0.016, the expected trade.
- **`be.neg` is still never right** (69 train acts, 19 val). A weight of 10.4 isn't enough; it needs more data or a different approach, not more weight.
- **Much more stable:** std 0.0011 vs 0.0075. The weighting removes most of the seed-to-seed swing in the rare classes (`el.sug` std 0.069 → 0.006).
- **No extra cost:** same time per run as exp01.
- **Next (not planned yet):** class weights at k = 3. k = 3 gained a little on most classes in exp02, and the two effects may add up.
