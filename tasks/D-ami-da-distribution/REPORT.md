# Task D report: do dialogue acts mark the evidence for meeting items?

Every number below comes from `run_analysis.py` (deterministic; tables in [results/results.md](results/results.md)). The choices were fixed in [preregistration.md](preregistration.md) before any prediction existed; the deviations are listed at the end.

## What was measured
- **Data:** AMI training teams (the SA set of the official full-corpus partition): 97 scenario meetings, 25 teams, 75,995 dialogue acts with words.
- **Labels:** each act was tagged with our ICSI 7-class taggers (`cs` suggest, `co` command, `aa` accept, `bk` backchannel, `ar` reject, `cc` commit, `other`), retrained on Kaggle:
  - DeBERTa-v3-base, k = 3: ICSI val macro-F1 0.567 (the primary tagger);
  - Qwen2.5-0.5B LoRA, k = 0: 0.492 (the robustness check).
- **Groups:** acts linked to DECISIONS (945), ACTIONS (255) and PROBLEMS (1,698) summary sentences are compared with acts that were extracted but linked to nothing (1,128, the main control). This asks "evidence for an item" against "important but not evidence".
- **Statistics:** lift = share in the group / share in the control. 95 % intervals come from a bootstrap over whole teams. Holm correction over the per-class tests. A within-meeting permutation test (Jensen–Shannon divergence) checks each item type's whole class distribution.

![Lift heatmap](results/fig_heatmap_deberta.png)

## Findings
**1. No strong signal under the pre-registered rule.** No supported class reaches lift ≥ 1.5 with a corrected interval excluding 1. The best is **decisions ↔ `cs` at 1.39** (95 % CI 1.13–1.84, Holm p = 0.015). It survives length control (1.33) and dropping low-confidence predictions (1.42). Qwen points the same way (1.43, CI 1.08–1.99), but not after Holm (p = 0.16).

**2. The distribution as a whole differs, modestly, for decisions and problems.** The permutation test rejects "no difference" for decisions (JSD 0.010, p = 0.0004) and problems (0.016, p = 0.0002) under DeBERTa. It does the same for decisions and problems under Qwen, plus actions there (p = 0.044). The divergences are small: the item types share most of their DA profile with other important acts.

**3. Dialogue acts separate *important* from *unimportant* far better than they separate item types.** Against acts that were not extracted (the secondary control), the picture is stark:
- `cs` is ×6.2 in decision evidence and ×5.7 in problem evidence;
- `bk` falls to ×0.04 and `aa` to ×0.19.

Almost no evidence act is a backchannel or a bare acceptance (figure below). Seen this way, a DA tagger is a cheap and strong **candidate filter** for evidence retrieval, more than an item-type classifier.

![Class shares per group](results/fig_shares.png)

**4. Actions lean on commitments and commands, but the counts are small.** Action evidence has `cc` ×1.85 (CI 1.02–3.17) and `co` ×2.21 (CI 1.00–4.76) against the main control. Against non-extracted acts it is `cc` ×10 and `co` ×4.3. Both rest on fewer than 30 acts (18 and 15), so under the pre-registered rule they are reported, not interpreted. Suggestions (`cs`) are, if anything, *less* common in action evidence (0.74).

**5. Problems avoid commitments.** Problem evidence has `cc` ×0.20 (Holm p = 0.004) and `co` ×0.40, again on fewer than 30 acts. Commitment language could still help tell an action item from a problem.

**6. Around decisions and actions the neighbours add nothing; around problems they show a debate.** Next to decision and action evidence, the acts within one or two turns look like those around control acts (no supported lift with an interval excluding 1). Next to problem evidence, the replies are different (distance 1, uncorrected):
- rejections `ar` ×1.85 (CI 1.12–3.21);
- acceptances `aa` ×1.29 (CI 0.97–2.05; at distance 1–2, ×1.32, CI 1.01–1.92);
- backchannels `bk` ×0.72 (CI 0.55–0.92).

A problem is raised and then argued over, not just acknowledged.

**7. Project-manager recaps don't explain decisions.** The PM speaks 51 % of decision evidence against 48 % of the control (lift 1.07, CI 0.87–1.30). The PM's decision evidence is a little less often `cs` than other speakers' (0.77, CI 0.57–1.04): a weak hint of recaps phrased as statements.

## Hypotheses
| | expected | found |
|---|---|---|
| H1, actions | `cs`, `cc`, `co` enriched | `cc` and `co` up (×1.9, ×2.2) on low counts; `cs` not enriched. **Partly, not testable at the required support.** |
| H2, problems | no elicit class in ICSI-7; weak signal | `cs` ×1.30 (uncorrected), commitments depleted; the distribution differs (p = 0.0002). **Weak, as expected.** |
| H3, decisions | weak, mostly `other` | `other` unchanged (0.98); `cs` ×1.39, Holm-significant. **Weak but real, and not mainly PM recaps.** |

## How much to trust it
- **Tagger:** the two taggers agree on 91 % of AMI acts (Cohen's κ = 0.72); most disagreements are `cs` ↔ `other`. Only 3.6 % of AMI acts get a top score below 0.5, so the models are confident on AMI. Their accuracy *on AMI* is unknown: this is a cross-corpus run with no AMI gold for the 7 classes.
- **Contaminated control:** some "extracted, unlinked" acts are real evidence one annotator's abstract missed. This pulls lifts toward 1, so the effects found are probably real and the nulls are weak evidence.
- **Small action group:** 255 acts in 25 teams. Most action cells fall below the support line.
- **Scenario only:** AMI has dialogue acts for one non-scenario meeting, so team-made versus scripted decisions can't be compared.

## Recommendation for the end-to-end comparison
1. **Use DAs to choose the evidence candidates, not to label the item.** Dropping `bk` and `aa` acts removes 14.7 % of non-extracted acts but only 0.7–1.6 % of each evidence group. Rank candidates up when they are `cs`, `co` or `cc`.
2. **Show the LLM a reduced set of cues** on the utterances:
   - `cs` (proposals, for decisions and problems);
   - `cc` / `co` (commitments and directives, for action items);
   - one "response" cue that keeps `ar` (rejection) apart from `aa` (acceptance), because the replies around problem evidence are where those two differ.
   
   Fold `bk` into plain text. This puts emphasis where signal was found and keeps the prompt light.
3. **Give the target utterance its tag, and its replies theirs:** for decisions and actions the neighbours added nothing, but for problems the replies (rejections up, backchannels down) are part of the evidence.
4. **Expect a modest gain for decisions and problems, and an unknown one for actions.** The first comparison with predicted tags can run as soon as the end-to-end pipeline exists: the taggers are trained and their weights are saved on Kaggle.

## Deviations from the pre-registration
- **Holm over 20 tests, not 21:** actions × `ar` has 0 acts, so its lift is undefined and has no p-value.
- **Optional logistic regression not run:** the length-controlled and confidence variants already address the length and confidence confounds it targets.
- **Neighbourhood, length and PM variants:** reported with uncorrected intervals, as planned. The length weights are computed once on the full sample, not re-estimated inside each bootstrap resample.
