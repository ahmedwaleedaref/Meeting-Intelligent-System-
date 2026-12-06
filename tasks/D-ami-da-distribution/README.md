# D — AMI dialogue-act distribution analysis (ICSI 7-class tagger)

## Goal
Measure whether AMI dialogue acts that are evidence for DECISIONS, ACTIONS or PROBLEMS summary sentences have a different distribution of predicted ICSI dialogue-act classes from acts that were extracted but not linked. The output is lift tables with team-level intervals, plus a recommendation on which DA classes to show the LLM in the end-to-end comparison. It no longer gates anything (supervisor meeting, 2026-12-04).

Full description: [task.md](task.md). Fixed choices: [preregistration.md](preregistration.md).

## Status
Done; the team review remains. Report: [REPORT.md](REPORT.md); every number: `run_analysis.py` → [results/results.md](results/results.md).

**Result:** no strong signal under the pre-registered rule. Decisions ↔ `cs` is the one Holm-significant supported lift (1.39, CI 1.13–1.84). The class distribution differs for decisions and problems (permutation p ≤ 0.0004). DAs separate evidence from non-extracted acts far more sharply (`cs` ×6, `bk` ×0.04). Actions lean on `cc` / `co` on low counts, and the replies to problem evidence are more often rejections (×1.85).

**Next:** team review of REPORT.md; then use the recommendation (DA as a candidate filter, a reduced cue set) in the end-to-end comparison.

## Decisions
- ICSI 7-class predicted labels only, AMI gold DA labels unused — decided with the user; the gold column is kept in the act table for later.
- DeBERTa-v3-base k = 3 (C1 exp04, seed 43) is primary, Qwen2.5-0.5B LoRA r16 k = 0 (C2 exp01, seed 42) is the robustness check — the best reported run of each family; no saved weights existed, so both are retrained on Kaggle.
- Training and AMI prediction run on Kaggle, nothing model-related runs locally — the user runs the notebook, and only predictions come back; the weights stay in the Kaggle output.
- C1 exp04's `"\n"` separator, not exp07's `[SEP]` — exp07 scored the same (0.550 vs 0.552), and exp04 is the documented run.
- Split: the official AMI full-corpus partition, by series — SA is analysed, SB + SC are held out; IB4005 is in no set (the AMI page excludes it).
- Analysis is scenario-only — AMI has DAs for one non-scenario meeting (IB4003, held out, no links), so the non-scenario variant can't run.
- AMI text rendered like ICSI v4: words only, punctuation as tokens, clitics split ("I 'm", "do n't") — the taggers see the input form they were trained on.
- Acts with no spoken words (gap / vocal sound only, ~7k, nearly all AMI fragments) are left out of the model input and the analysis — nothing to tag; 5 of them are extracted, none linked.
- Analysis: lift against extracted-unlinked acts, team bootstrap (5,000), Holm, within-meeting permutation JSD (5,000), seed 20261206 — fixed in preregistration.md before any prediction.
- A reversed act range in the source (IS1004c, act 203..204 in file order) keeps only its two endpoints — the act file is not in id order; the one case is listed in the sanity report.

## Experiments

| Exp | Question | Result | Conclusion |
|-----|----------|--------|------------|
| — | Prediction run (`notebooks/kaggle_d_ami_predict.ipynb`): retrain both taggers, tag 110,795 AMI acts | DeBERTa val 0.5668 (reported 0.5624), Qwen 0.4924 (reported 0.4924); 0 truncated; κ = 0.72 on AMI | both best runs reproduced; weights in the notebook's Kaggle output (kept only if that version was saved) |
| — | Lift analysis (`run_analysis.py`, pre-registered) | decisions `cs` 1.39 (Holm p = 0.015); JSD p ≤ 0.0004 for decisions and problems; no strong signal | DAs are a strong evidence filter and a modest item-type cue; see REPORT.md |
