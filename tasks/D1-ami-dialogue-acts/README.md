# D1 — AMI dialogue-act classification (DeBERTa-v3-base)

## Goal
Run the C1 encoder recipe on a second corpus: tag every AMI dialogue act with one of AMI's 15 dialogue-act types. The primary metric is val macro-F1 over the 15 classes (`macro_f1_15`); accuracy is also reported, since that is what the AMI literature reports. The question is how far the C1 setup (k, lr, epochs) transfers to AMI.

**Approval:** approved by the project lead on 2026-12-08 (PROTOCOL §2.4).

## Status
exp01 to exp04 done.
- Data built: `data/ami_v1_meetings`, 98 / 21 / 20 meetings, 77,595 / 17,305 / 15,869 dialogue acts.
- Code: label sets are now a parameter of the dataset and the harness; the default stays the 7 MRDA classes.
- exp01 to exp04 done. Adopted setting: k = 0, class weights (power 0.5): val `macro_f1_15` 0.5246 ± 0.0011.

## Data
- Source: AMI NXT manual annotations 1.6.2. Built from `words/` and `dialogueActs/` by `scripts/make_ami_meeting_files.py` (parser: `src/smi/data/ami.py`).
- Each row is one dialogue act: `{seg_id, position, speaker, start, text, label}`, in time order per meeting. Labels are the ontology short names (`smi.labels.AMI_DA_LABELS`).
- Class shares over all splits:

  | | | | | | |
  |---|---|---|---|---|---|
  | `inf` 30.2% | `ass` 19.3% | `bck` 11.3% | `fra` 8.8% | `sug` 8.5% | `stl` 7.6% |
  | `el.inf` 3.8% | `und` 2.1% | `el.ass` 2.0% | `be.pos` 2.0% | `oth` 2.0% | `off` 1.4% |
  | `el.sug` 0.6% | `el.und` 0.2% | `be.neg` 0.1% | | | |

- Val has only 19 `be.neg` and 44 `el.und` acts, so those classes' F1 is noisy.

## Decisions
- **15 classes, all scored.** AMI has no catch-all class like ICSI's `other` (its `oth` is a real, small type).
- **Splits: the AMI full-corpus partition** ([AMI datasets page](https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml)), restricted to meetings with dialogue acts.
  - val: ES2003, ES2011, IS1008, TS3004, TS3006, IB4003
  - test: ES2004, ES2014, IS1009, TS3003, TS3007, never read (§7)
  - train: the rest (exactly the 98 scenario-only SA meetings)
  - Checked against the datasets page on 2026-12-08. The script lists the page's full SB and SC series. Of the non-scenario meetings in those lists, only IB4003 has dialogue acts. No EN or IN meeting does, and neither does IB4005, which the page leaves out of every split.
  - The only difference from the scenario-only partition (the page's default when a paper doesn't say) is IB4003 in val. Test is identical.
  - Reason: standard and comparable with published AMI work.
- **Model selection on val, not CV folds.** It's the same practice as C1.
- **Dropped 7,118 acts with no words** (a laugh or a gap, almost all typed Fragment) **and 28 with no type.** They have no text to classify. The ICSI release excluded non-speech segments the same way.
- **C1's adopted setting as the start:** lr 1e-5, 3 epochs, batch 32, fp16 + fused AdamW, markers `[T] … [/T]`, plain cross-entropy. This measures transfer before tuning anything.
- **Branch built on `C1/encoder-baseline`,** to reuse its context, separator and speaker-tag options and its Kaggle notebooks. It merges after C1.

## Experiments

| Exp | Question | Result | Conclusion |
|-----|----------|--------|------------|
| [exp01](experiments/exp01_baseline-k0/NOTE.md) | k = 0 baseline with C1's adopted setting, 3 seeds: how well does the C1 recipe do on AMI's 15 classes? | 0.4953 ± 0.0075 (accuracy 0.6641 ± 0.0034); ~17 min per seed | trains cleanly; `el.und` and `be.neg` never right (F1 0); the D1 reference |
| [exp02](experiments/exp02_context-k3/NOTE.md) | Context k = 3, 3 seeds: does C1's context gain (+0.030) carry over to AMI? | 0.5023 ± 0.0049 (accuracy 0.6805 ± 0.0060); ~28 min per seed | +0.007, below the seed std: not adopted (narrowly). 10 of 13 classes gain a little, accuracy +0.016 on every seed |
| [exp03](experiments/exp03_class-weights/NOTE.md) | Class-weighted cross-entropy (inverse square root of the train counts) at k = 0: does macro-F1 improve? | **0.5246 ± 0.0011** (accuracy 0.6482 ± 0.0009); ~17 min per seed | **adopted**: +0.029, every seed; `el.und` 0 → 0.35, `el.sug` +0.11, `und` +0.09; `be.neg` still 0; accuracy −0.016 |
| [exp04](experiments/exp04_cross-corpus-view/NOTE.md) | Cross-corpus view on the best run, no retraining: per-class F1 of the classes AMI shares with C1 (`sug`↔`cs`, `bck`↔`bk`, `off`↔`cc`) | AMI k = 0: 0.597 / 0.686 / 0.613; ICSI k = 0: 0.502 / 0.612 / 0.476 | all three better on AMI (+0.07 to +0.14), probably because AMI has no catch-all `other`; a real cross-corpus test is still open |
