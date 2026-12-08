# exp02: AMI dialogue acts, context k = 3

## Question
Does C1's context gain carry over to AMI? With 3 dialogue acts before and 3 after the target (k = 3), how does val `macro_f1_15` compare with k = 0 (exp01)? On ICSI, k = 3 gave +0.030, mostly on `aa`.

## Setup (change vs exp01)
- **Same as exp01:** `ami_v1` data, `--labels ami_da`.
  - DeBERTa-v3-base, lr 1e-5, 3 epochs, batch 32, warmup 10%, weight decay 0.01, clipping 1.0.
  - Plain cross-entropy, fp16 + fused AdamW, markers `[T] … [/T]`.
  - The best epoch is chosen by val `macro_f1_15`.
- **Changed:** `past_k = future_k = 3`. This is C1 exp04's setting.
  - Context is clipped at meeting boundaries.
  - The separator is `"\n"`, which DeBERTa's tokenizer turns into a plain space.
- **Seeds:** 42, 43, 44.
- **Run in parallel with exp01**, since it doesn't depend on exp01's result.
- **Memory:** AMI dialogue acts are short (6.1 words on average, train and val). So k = 3 inputs should be no longer than ICSI's (C1 exp04's longest batch: 32 × 264 tokens, no out-of-memory error). The notebook checks it with one real step before the runs.

## How it was run
- **Notebook:** `notebooks/kaggle_d1_exp02_ami_context_k3.ipynb` (Kaggle, GPU T4 × 2, two runs at a time). Branch `D1/ami-dialogue-acts`, commit: _fill in from the `git log` line of the "Code and packages" cell_.
- **Memory check:** longest training batch 32 × 195 tokens (ICSI k = 3: 32 × 264). Peak 9.1 GB allocated, 9.3 GB reserved, of 15.6 GB.
- **Batches:** 7,275 optimizer steps = 2,425 batches per epoch × 3.
- **Command per seed:** `CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=src python scripts/trial_run.py --mode flat --labels ami_da --seeds <seed> --lr 1e-5 --epochs 3 --past-k 3 --future-k 3 --name d1_exp02_k3 --data-root <DATA_ROOT> --model microsoft/deberta-v3-base --out-dir /kaggle/working/runs`
- **Run folders:** `d1_exp02_k3_seed42`, `d1_exp02_k3_seed43`, `d1_exp02_k3_seed44`.
- **Expected time:** ~31 min per run, as in C1 exp04. About 1 h 10 min for the 3 seeds on 2 GPUs, including setup.

## Decision rule
Written before the runs. k = 3 is adopted for exp03 if its mean `macro_f1_15` beats k = 0 by more than the larger of the two seed standard deviations, and at least 2 of the 3 seeds improve over the same seed at k = 0. Otherwise k = 0 stays.

## Result
_pending_

## Conclusion
_pending_
