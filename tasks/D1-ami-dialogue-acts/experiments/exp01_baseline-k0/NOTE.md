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
- **Notebook:** `notebooks/kaggle_d1_exp01_ami_baseline_k0.ipynb` (Kaggle, GPU T4 × 2, two runs at a time). Branch `D1/ami-dialogue-acts`, commit: _fill in from the `git log` line of the "Code and packages" cell_.
- **Command per seed:** `CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=src python scripts/trial_run.py --mode flat --labels ami_da --seeds <seed> --lr 1e-5 --epochs 3 --past-k 0 --future-k 0 --name d1_exp01_k0 --data-root <DATA_ROOT> --model microsoft/deberta-v3-base --out-dir /kaggle/working/runs`
- **Run folders:** `d1_exp01_k0_seed42`, `d1_exp01_k0_seed43`, `d1_exp01_k0_seed44`.

## Result
_pending_

## Conclusion
_pending_
