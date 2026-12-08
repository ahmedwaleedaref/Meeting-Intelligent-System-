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
All 3 runs finished (Kaggle version 1 of `notebookd341d9307a`, commit `d843871`, 2 × T4), with exit code 0 and no out-of-memory error. 0 truncated train inputs, and every seed selected epoch 3. ~9.4 min per epoch including validation, ~28 min per run, 64 min for the whole notebook.

| seed | `macro_f1_15` | accuracy | val `macro_f1_15` per epoch |
|---|---|---|---|
| 42 | 0.4967 | 0.6758 | 0.451, 0.482, 0.497 |
| 43 | 0.5055 | 0.6784 | 0.447, 0.486, 0.506 |
| 44 | 0.5047 | 0.6873 | 0.454, 0.495, 0.505 |
| **mean ± std** | **0.5023 ± 0.0049** | **0.6805 ± 0.0060** | |

Per-class F1, mean (std) over the 3 seeds:

| `bck` | `stl` | `fra` | `inf` | `sug` | `ass` | `el.inf` | `el.sug` | `el.ass` | `el.und` | `off` | `und` | `be.pos` | `be.neg` | `oth` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.712 (0.007) | 0.682 (0.009) | 0.779 (0.004) | 0.765 (0.005) | 0.632 (0.011) | 0.600 (0.017) | 0.675 (0.010) | 0.235 (0.018) | 0.512 (0.032) | **0.000** | 0.626 (0.010) | 0.211 (0.034) | 0.676 (0.009) | **0.000** | 0.429 (0.002) |

- **`el.und` and `be.neg` are never predicted correctly** by any seed (129 and 69 train acts). Each costs 1/15 = 0.067 of the macro-F1. exp03 targets exactly this.
- **Weak:** `el.sug` 0.24 and `und` 0.21.
- **The curves still rise at epoch 3** (+0.010 to +0.019 from epoch 2). More epochs may help; this is not tested here.
Against k = 0 (exp01), the same seeds:

| seed | k = 0 | k = 3 | difference |
|---|---|---|---|
| 42 | 0.5030 | 0.4967 | −0.006 |
| 43 | 0.4949 | 0.5055 | +0.011 |
| 44 | 0.4880 | 0.5047 | +0.017 |
| **mean ± std** | 0.4953 ± 0.0075 | 0.5023 ± 0.0049 | **+0.007** |

Accuracy: 0.6641 ± 0.0034 → 0.6805 ± 0.0060 (+0.016; every seed improves).

Per-class F1, mean over the 3 seeds:

| | `bck` | `stl` | `fra` | `inf` | `sug` | `ass` | `el.inf` | `el.sug` | `el.ass` | `el.und` | `off` | `und` | `be.pos` | `be.neg` | `oth` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k = 0 | 0.686 | 0.672 | 0.770 | 0.744 | 0.597 | 0.589 | 0.659 | 0.285 | 0.524 | 0.000 | 0.613 | 0.183 | 0.688 | 0.000 | 0.419 |
| k = 3 | 0.712 | 0.682 | 0.779 | 0.765 | 0.632 | 0.600 | 0.675 | 0.235 | 0.512 | 0.000 | 0.626 | 0.211 | 0.676 | 0.000 | 0.429 |
| difference | +0.026 | +0.010 | +0.009 | +0.021 | +0.035 | +0.012 | +0.016 | −0.050 | −0.012 | 0 | +0.013 | +0.028 | −0.012 | 0 | +0.010 |

## Conclusion
- **Not adopted under the decision rule, narrowly.** The gain, +0.0070, is just below the larger seed std (0.0075), though 2 of 3 seeds improve. exp03 runs at k = 0.
- **The context does help most classes, a little.** 10 of the 13 classes with non-zero F1 improve, by +0.009 to +0.035 (`sug` +0.035, `und` +0.028, `bck` +0.026, `inf` +0.021). Accuracy rises on every seed (+0.016).
- **What hides it in the macro-F1:** `el.sug` −0.050. That's within its own noise (std 0.069 at k = 0, 517 train acts), so it's not evidence that context hurts `el.sug`.
- **Much smaller gain than on ICSI** (+0.030, mostly `aa` +0.144). No AMI class depends on context the way ICSI's `aa` (an acceptance vs a non-target) does.
- **Cost:** ~1.7× the time (28 vs 17 min per run).
- **Open:** with 5 or more seeds the +0.007 might clear the noise. That's cheap at ~17–28 min per run, if it's worth settling.
