# Pre-registration: AMI dialogue-act distribution with the ICSI 7-class tagger

Written and committed **before** any AMI prediction exists (the Kaggle notebook had not run). Every choice below is fixed. A deviation is reported as a deviation, with its reason, next to the pre-registered result.

## Question
Do AMI dialogue acts that are evidence for a DECISIONS, ACTIONS or PROBLEMS summary sentence have a different distribution of **predicted ICSI dialogue-act classes** from acts that were also judged important (extracted) but are not evidence?

## Labels
- **Class set:** the 7 ICSI classes of `src/smi/labels.py`: `cs` suggest, `co` command, `aa` accept, `bk` acknowledge/backchannel, `ar` reject, `cc` commit, `other`. The primary analysis uses all 7, as predicted (the arg-max class).
- **Primary tagger:** DeBERTa-v3-base, k = 3 / 3, retrained as C1 exp04 seed 43. **Robustness tagger:** Qwen2.5-0.5B LoRA r16, k = 0, retrained as C2 exp01 `lora_r16` seed 42. Both are trained on ICSI v4 train, with the epoch selected on ICSI val.
- AMI's gold 15-class labels are **not** used (decided with the user). There is no AMI gold for the 7 classes, so tagger accuracy on AMI is unknown; the write-up says so.

## Data
- AMI manual annotations v1.6.2, act table `data/interim/ami/acts.jsonl` (`scripts/make_ami_acts.py`), one row per act.
- **Scope:** meetings with all three layers (DAs, extractive summary, links) in the **analysis split**: SA of the AMI full-corpus partition (`src/smi/data/ami/split.py`). That is 97 scenario meetings from 25 teams. SB and SC (41 meetings) are never analysed.
- **Non-scenario:** AMI has dialogue acts for only one non-scenario meeting (IB4003, held out, and without links). So the PDF's scenario vs non-scenario variant cannot be run, and every result is scenario-only.
- **Left out:** acts with no spoken words (no tagger label; 5,084 in scope, 5 of them extracted), and the 1 act linked but not extracted.

## Groups (acts with text, analysis split)
| group | definition | role | size |
|---|---|---|---|
| linked: decisions | extracted, linked to ≥ 1 DECISIONS sentence | signal | 945 |
| linked: actions | extracted, linked to ≥ 1 ACTIONS sentence | signal | 255 |
| linked: problems | extracted, linked to ≥ 1 PROBLEMS sentence | signal | 1,698 |
| abstract only | extracted, linked only to ABSTRACT sentences | reported, not a signal group | 9,433 |
| extracted, unlinked | extracted, no link | **main control** | 1,128 |
| not extracted | every other act | secondary control | 62,673 |

An act linked to several item types counts in each (137 acts; the overlaps are reported in `reports/sanity.md`).

## Measures
- **Primary:** lift(c, t) = share of class c in group t / share of c in *extracted, unlinked*. Shares are pooled over acts.
- **Secondary:** the same ratio against *not extracted*.
- **Interval:** 95 % percentile interval of log lift, from a cluster bootstrap that resamples **teams** (series) with replacement. 5,000 resamples, seed 20261206. A resample where the control share of c is 0 leaves log lift undefined: those resamples are dropped and counted.
- **Per-class p-value:** two-sided, from the same bootstrap: p = min(1, 2 × min(share of resamples with log lift ≤ 0, share ≥ 0)), floored at 1/5,000.
- **Correction:** **Holm** over the 7 classes × 3 item types = 21 primary tests, at α = 0.05.
- **Whole-distribution test, per item type:** among extracted acts that are in *linked: t* or *extracted, unlinked*, shuffle the "linked to t" flag **within each meeting**. The statistic is the Jensen–Shannon divergence (base 2) between the two class distributions. 5,000 permutations, seed 20261206; p = (1 + #{JSD_perm ≥ JSD_obs}) / (1 + 5,000).
- **Minimum support:** a class is interpreted only with ≥ 30 acts in the linked group. Below that it is reported, marked "low support", and not interpreted.
- **Strong signal:** lift ≥ 1.5 (or ≤ 1/1.5 for depletion), Holm-corrected p < 0.05, and the 95 % interval excluding 1.

## Hypotheses, mapped to the 7 classes (guesses from the task drafts, not results)
- **H1, actions:** `cs` and `cc` are enriched (suggestions and commitments carry action items); `co` too, if it has support.
- **H2, problems:** the ICSI set has no elicit class, so the PDF's H2 cannot be tested as written. Expectation: weak signal; `other` (which holds questions) is possibly enriched.
- **H3, decisions:** weak signal, mostly `other`; `aa` (acceptance) is possibly enriched.

## What counts as primary
- **Primary:** DeBERTa labels, all 7 classes, the three item types against *extracted, unlinked*, Holm over 21.
- **Secondary, reported in full but not used for the strong-signal label:** the lift against *not extracted*; the Qwen labels (same tables, plus agreement with DeBERTa as Cohen's κ and a confusion table); the variants below.

## Variants (secondary)
1. **Without `bk`:** shares renormalised over the 6 other classes (`bk` is the ICSI counterpart of AMI's information-free classes).
2. **Neighbourhood:** the class distribution of the acts at distance 1, and at distance 1–2, around each linked act (in time order, same meeting, any speaker), against the same window around extracted-unlinked acts.
3. **Length control:** extracted, unlinked acts reweighted to the linked group's word-count distribution (bins: 1–2, 3–5, 6–10, 11–20, > 20 words), lift recomputed.
4. **Project-manager recaps (H3):** the share of decision-linked acts spoken by the PM against the PM's share of extracted-unlinked acts, and the class distribution of PM vs other speakers within decision-linked acts.
5. **Confidence:** the main table restricted to acts whose top predicted score is ≥ 0.5.
6. **Optional:** logistic regression among extracted acts (linked to t vs unlinked) on class + log word count + role, with team-clustered errors.

## Deliverables
`tasks/D-ami-da-distribution/run_analysis.py`, one script that writes every table and the log-lift heatmap to `results/` from `acts.jsonl` plus the two `predictions.jsonl`, deterministic with the seed above; and `REPORT.md`, about two pages: findings per hypothesis, DeBERTa vs Qwen, the caveats (cross-corpus tagger, contaminated control, scenario-only), and a recommendation for the end-to-end comparison.
