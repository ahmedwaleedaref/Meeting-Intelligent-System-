"""
Lift of dialogue-act classes in a group of acts against a control group, with a cluster bootstrap over teams, Holm
correction, and a within-meeting permutation test (Jensen-Shannon divergence). Task D, preregistration.md.

The unit of observation is one (cluster, group, class, weight) row:
    cluster : index of the resampling unit (an AMI series = one team)
    group   : index of the group the act is in (an act in several groups gives one row per group)
    class   : index of its dialogue-act class
    weight  : 1 for a plain count ; other values for the length-controlled variant
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LiftCell:
    group: str
    cls: str
    n_group: float        # weighted count of this class in the group
    group_total: float
    share_group: float
    n_control: float
    control_total: float
    share_control: float
    lift: float           # share_group / share_control ; nan if share_control is 0
    ci_low: float         # 95 % percentile interval of the lift (from log lift)
    ci_high: float
    p: float              # two-sided bootstrap p for log lift = 0
    dropped: int          # resamples with an undefined log lift (a share of 0)


def counts_tensor(cluster: np.ndarray, group: np.ndarray, cls: np.ndarray, weight: np.ndarray,
                  n_clusters: int, n_groups: int, n_classes: int) -> np.ndarray:
    """weighted counts, shape (clusters, groups, classes)."""
    flat = (cluster * n_groups + group) * n_classes + cls
    counts = np.bincount(flat, weights=weight, minlength=n_clusters * n_groups * n_classes)
    return counts.reshape(n_clusters, n_groups, n_classes)


def bootstrap_totals(counts: np.ndarray, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """
    resample whole clusters with replacement : returns the summed counts of every resample , shape (B, groups, classes).
    multiplicity matrix (B, clusters) @ counts (clusters, groups*classes).
    """
    n_clusters = counts.shape[0]
    draws = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    multiplicity = np.zeros((n_resamples, n_clusters))
    np.add.at(multiplicity, (np.repeat(np.arange(n_resamples), n_clusters), draws.ravel()), 1)
    return (multiplicity @ counts.reshape(n_clusters, -1)).reshape(n_resamples, *counts.shape[1:])


def bootstrap_p(log_lifts: np.ndarray) -> float:
    """two-sided : min(1, 2 * min(P(log lift <= 0), P(log lift >= 0))) , floored at 1 / number of resamples."""
    n = len(log_lifts)
    if n == 0:
        return float("nan")
    p = 2 * min(np.mean(log_lifts <= 0), np.mean(log_lifts >= 0))
    return float(min(1.0, max(p, 1.0 / n)))


def lift_table(
    counts: np.ndarray,
    groups: list[str],
    classes: list[str],
    signal_groups: list[str],
    control: str,
    n_resamples: int,
    rng: np.random.Generator,
) -> list[LiftCell]:
    """one LiftCell per (signal group, class) : point lift on the full data , interval and p from the bootstrap."""
    totals = counts.sum(axis=0)
    boot = bootstrap_totals(counts, n_resamples, rng)
    c = groups.index(control)
    boot_control = boot[:, c, :] / boot[:, c, :].sum(axis=1, keepdims=True)
    cells = []
    for name in signal_groups:
        g = groups.index(name)
        boot_group = boot[:, g, :] / boot[:, g, :].sum(axis=1, keepdims=True)
        for k, cls in enumerate(classes):
            share_g = totals[g, k] / totals[g].sum()
            share_c = totals[c, k] / totals[c].sum()
            lift = share_g / share_c if share_c > 0 else float("nan")
            a, b = boot_group[:, k], boot_control[:, k]
            ok = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
            log_lift = np.log(a[ok]) - np.log(b[ok])
            if len(log_lift):
                low, high = np.exp(np.percentile(log_lift, [2.5, 97.5]))
            else:
                low = high = float("nan")
            cells.append(LiftCell(
                group=name, cls=cls,
                n_group=float(totals[g, k]), group_total=float(totals[g].sum()), share_group=float(share_g),
                n_control=float(totals[c, k]), control_total=float(totals[c].sum()), share_control=float(share_c),
                lift=float(lift), ci_low=float(low), ci_high=float(high),
                p=bootstrap_p(log_lift), dropped=int((~ok).sum()),
            ))
    return cells


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values , in the input order (nan stays nan , and is not counted)."""
    indexed = [(p, i) for i, p in enumerate(p_values) if not np.isnan(p)]
    indexed.sort()
    m = len(indexed)
    adjusted = [float("nan")] * len(p_values)
    running = 0.0
    for rank, (p, i) in enumerate(indexed):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence , base 2 (between 0 and 1). Inputs are counts or probabilities."""
    p = p / p.sum()
    q = q / q.sum()
    m = (p + q) / 2

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def permutation_jsd(meeting: np.ndarray, flag: np.ndarray, cls: np.ndarray, n_classes: int,
                    n_permutations: int, rng: np.random.Generator) -> tuple[float, float]:
    """
    observed JSD between the class distributions of flag = 1 and flag = 0 , and its permutation p-value when the
    flags are shuffled within each meeting : p = (1 + #{JSD_perm >= JSD_obs}) / (1 + n_permutations).
    """
    order = np.argsort(meeting, kind="stable")
    meeting, flag, cls = meeting[order], flag[order].astype(bool), cls[order]

    def statistic(f: np.ndarray) -> float:
        return jensen_shannon(np.bincount(cls[f], minlength=n_classes).astype(float),
                              np.bincount(cls[~f], minlength=n_classes).astype(float))

    observed = statistic(flag)
    _, meeting_index = np.unique(meeting, return_inverse=True)
    exceed = 0
    for _ in range(n_permutations):
        # sorting by (meeting , random key) is a random permutation inside every meeting
        within = np.lexsort((rng.random(len(flag)), meeting_index))
        if statistic(flag[within]) >= observed - 1e-12:
            exceed += 1
    return observed, (1 + exceed) / (1 + n_permutations)


def cohen_kappa(a: list[str], b: list[str], labels: list[str]) -> float:
    index = {label: i for i, label in enumerate(labels)}
    table = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        table[index[x], index[y]] += 1
    n = table.sum()
    observed = np.trace(table) / n
    expected = float((table.sum(axis=1) @ table.sum(axis=0)) / n**2)
    return float((observed - expected) / (1 - expected))
