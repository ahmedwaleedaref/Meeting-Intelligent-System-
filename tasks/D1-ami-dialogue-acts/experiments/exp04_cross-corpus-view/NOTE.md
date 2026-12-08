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
| `sug` / `cs` | 0.502 | 0.525 | 0.597 | 0.632 | _exp03_ |
| `bck` / `bk` | 0.612 | 0.619 | 0.686 | 0.712 | _exp03_ |
| `off` / `cc` | 0.476 | 0.455 | 0.613 | 0.626 | _exp03_ |

## Conclusion
_pending exp03_
