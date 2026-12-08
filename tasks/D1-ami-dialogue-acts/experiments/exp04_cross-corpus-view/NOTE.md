# exp04: cross-corpus view of the classes AMI shares with C1

## Question
Three AMI types roughly match a C1 (ICSI / MRDA) class. Does the same recipe find them as well on AMI as on ICSI? This needs no training: it compares the per-class F1 that exp01 to exp03 and C1 already report.

## Setup
- **The pairs** (MRDA definitions from `concepts/mrda-tags-and-adjacency-pairs.md`):

  | AMI | MRDA | how close |
  |---|---|---|
  | `sug` (suggest) | `cs` (suggestion) | close; AMI's `sug` also covers what MRDA calls a command (`co`) |
  | `bck` (backchannel) | `bk` (acknowledgement / backchannel) | close; MRDA's bare backchannel `b` is not `bk` (it is `other` in C1) |
  | `off` (offer) | `cc` (commitment) | loose: an offer to do something vs an explicit promise |

- **Runs compared:** the same recipe (DeBERTa-v3-base, lr 1e-5, 3 epochs, batch 32), mean per-class F1 over seeds 42, 43, 44.
  - ICSI: C1 exp03 adopted cell (k = 0) and C1 exp04 (k = 3).
  - AMI: D1 exp01 (k = 0), exp02 (k = 3), exp03 (k = 0, class weights).
- **Caveat:** the F1 of a class depends on what it competes with. ICSI has 7 classes with a large `other` (most segments); AMI has 15 and no catch-all. So equal F1 doesn't mean equal difficulty. The comparison shows only whether the recipe finds the shared acts at a similar level.

## Result
Per-class F1, mean over 3 seeds:

| pair | ICSI k = 0 | ICSI k = 3 | AMI k = 0 | AMI k = 3 | AMI k = 0, class weights |
|---|---|---|---|---|---|
| `sug` / `cs` | 0.502 | 0.525 | 0.597 | 0.632 | 0.600 |
| `bck` / `bk` | 0.612 | 0.619 | 0.686 | 0.712 | 0.681 |
| `off` / `cc` | 0.476 | 0.455 | 0.613 | 0.626 | 0.593 |

## Conclusion
- **All three shared acts are found better on AMI than on ICSI**, by +0.07 to +0.14 at the same k:
  - `sug` 0.597 vs `cs` 0.502;
  - `bck` 0.686 vs `bk` 0.612;
  - `off` 0.613 vs `cc` 0.476.
- **The likely reason is the label set, not the corpus.** On ICSI these classes compete with a large `other` that holds everything else, including the bare backchannel `b` next to `bk`. On AMI every act has a specific type, so a suggestion competes only with other specific types. This is a hypothesis; the comparison can't separate it from corpus differences (AMI's scripted design scenario, shorter acts).
- **Context moves them the same way on both corpora, slightly:** `sug`/`cs` +0.035 / +0.023, `bck`/`bk` +0.026 / +0.007. `off`/`cc` is the exception on ICSI (−0.021, within its noise).
- **Class weights cost the shared classes a little** (`off` −0.020, `bck` −0.005), as with the other frequent classes in exp03.
- **For the project:** a model trained on AMI's `sug` / `off` is a usable source of proposal and commitment signals (F1 ~0.6). Whether it transfers to ICSI's `cs` / `cc` needs a real cross-corpus test (train on one, evaluate on the other with the mapping), which this view doesn't do.
