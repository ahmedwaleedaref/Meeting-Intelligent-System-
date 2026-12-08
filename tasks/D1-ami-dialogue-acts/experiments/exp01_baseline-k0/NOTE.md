# exp01: AMI dialogue acts, k = 0 baseline

## Question
How well does C1's adopted recipe do on AMI's 15 dialogue-act types? This sets the reference for every later D1 experiment, and the seed spread that later differences are judged against.

## Setup
- **Data:** `ami_v1` (`scripts/make_ami_meeting_files.py`), with 77,595 train and 17,305 val dialogue acts.
- **Model and training:** C1's exp03 adopted cell.
  - DeBERTa-v3-base, lr 1e-5, 3 epochs, batch 32, warmup 10%, weight decay 0.01, clipping 1.0.
  - Plain cross-entropy, fp16 + fused AdamW.
  - k = 0, markers `[T] … [/T]`.
- **Labels:** `--labels ami_da`, the 15 classes. The best epoch is chosen by val `macro_f1_15`.
- **Seeds:** 42, 43, 44.

## How it was run
- **Notebook:** `notebooks/kaggle_d1_exp01_ami_baseline_k0.ipynb` (Kaggle, GPU T4 × 2, two runs at a time). Branch `D1/ami-dialogue-acts`, commit `9842948`. The run waited in the queue until after that commit was pushed; it adds only `--class-weight-power`, off by default, so this run is plain cross-entropy as planned (`class_weight_power: null` in `settings.json`).
- **Memory check:** longest training batch 32 × 84 tokens. Peak 5.4 GB allocated, 5.8 GB reserved, of 15.6 GB.
- **Command per seed:** `CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=src python scripts/trial_run.py --mode flat --labels ami_da --seeds <seed> --lr 1e-5 --epochs 3 --past-k 0 --future-k 0 --name d1_exp01_k0 --data-root <DATA_ROOT> --model microsoft/deberta-v3-base --out-dir /kaggle/working/runs`
- **Run folders:** `d1_exp01_k0_seed42`, `d1_exp01_k0_seed43`, `d1_exp01_k0_seed44`.

## Result
All 3 runs finished (Kaggle version 1 of `notebook6c8d37666f`), with exit code 0. Every seed selected epoch 3. ~5.4 min per epoch including validation, ~17 min per run, ~40 min for the whole notebook.

| seed | `macro_f1_15` | accuracy | val `macro_f1_15` per epoch |
|---|---|---|---|
| 42 | 0.5030 | 0.6680 | 0.447, 0.485, 0.503 |
| 43 | 0.4949 | 0.6621 | 0.450, 0.490, 0.495 |
| 44 | 0.4880 | 0.6621 | 0.447, 0.479, 0.488 |
| **mean ± std** | **0.4953 ± 0.0075** | **0.6641 ± 0.0034** | |

Per-class F1, mean (std) over the 3 seeds:

| `bck` | `stl` | `fra` | `inf` | `sug` | `ass` | `el.inf` | `el.sug` | `el.ass` | `el.und` | `off` | `und` | `be.pos` | `be.neg` | `oth` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.686 (0.007) | 0.672 (0.022) | 0.770 (0.002) | 0.744 (0.002) | 0.597 (0.007) | 0.589 (0.005) | 0.659 (0.002) | 0.285 (0.069) | 0.524 (0.002) | **0.000** | 0.613 (0.005) | 0.183 (0.040) | 0.688 (0.007) | **0.000** | 0.419 (0.005) |

## Conclusion
- **The C1 recipe trains cleanly on AMI:** 0.495 ± 0.008 `macro_f1_15`, 66.4% accuracy.
  - The two numbers can't be compared with C1's 0.552 `macro_f1_6`: there are 15 classes here, two of them below 0.2% of the data.
- **Two classes are never right:** `el.und` (129 train acts) and `be.neg` (69). Together they cost 2/15 = 0.133 of the macro-F1.
- **Weak:** `und` 0.18 and `el.sug` 0.29. `el.sug` is also the noisiest (std 0.069).
- **Still rising at epoch 3** (+0.009 to +0.018 from epoch 2), as in C1 at k = 0.
- **Spread:** std 0.0075, close to C1's k = 0 (0.0059). This is the reference noise for D1.
