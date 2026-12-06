# Task D: dialogue-act distribution analysis on AMI

Source: "Task Drafts: DA Distribution Analysis and Scheme Definitions" (2026-12-04), Task 1, adapted with the user: the DA labels come from our ICSI 7-class taggers predicted on AMI, not from AMI's gold labels.

## Role
A supporting analysis, not the go/no-go (that moved to the end-to-end comparison). It should show where dialogue acts carry signal for each item type, shape how DAs are given to the LLM in the end-to-end comparison (which classes, in what form), and set expectations before that comparison runs.

## Steps
1. **Loader:** AMI XML → one row per act with word and time spans (`src/smi/data/ami/acts.py`, `scripts/make_ami_acts.py`), so the table joins with any segmentation.
2. **Sanity checks:** share extracted per meeting, share of extracted acts linked, acts with no DA label or no words, summaries per meeting (`scripts/ami_sanity.py` → `reports/sanity.md`).
3. **Inventory:** meetings with all three layers, scenario vs non-scenario, analysis split only.
4. **Pre-registration:** `preregistration.md`, committed before any prediction exists.
5. **Predictions (Kaggle, run by the user):** retrain the two taggers, then predict every AMI act (`notebooks/kaggle_d_ami_predict.ipynb`) → `ami_predictions.zip`.
6. **Main analysis:** lift tables per item type with intervals, plus the permutation test.
7. **Variants.**
8. **Write-up:** `REPORT.md`.

## Done when
Every number is reproducible from `run_analysis.py` in this folder, and the team has reviewed the write-up.
