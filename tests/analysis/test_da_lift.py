"""The task-D statistics on synthetic data whose answer is known."""

import math

import numpy as np
import pytest

from smi.analysis.da_lift import (
    bootstrap_p,
    cohen_kappa,
    counts_tensor,
    holm,
    jensen_shannon,
    lift_table,
    permutation_jsd,
)

GROUPS = ["signal", "control"]
CLASSES = ["a", "b"]


def _counts(per_cluster: list[tuple[int, int, int, int]]) -> np.ndarray:
    """per cluster : (signal a , signal b , control a , control b) counts."""
    rows = []
    for k, (sa, sb, ca, cb) in enumerate(per_cluster):
        rows += [(k, 0, 0)] * sa + [(k, 0, 1)] * sb + [(k, 1, 0)] * ca + [(k, 1, 1)] * cb
    cluster, group, cls = (np.array(x) for x in zip(*rows))
    return counts_tensor(cluster, group, cls, np.ones(len(rows)), len(per_cluster), 2, 2)


def test_point_lift_is_the_share_ratio():
    # signal : a 60 % , control : a 20 % -> lift(a) = 3 , lift(b) = 0.4 / 0.8 = 0.5
    counts = _counts([(30, 20, 10, 40)] * 10)
    cells = {c.cls: c for c in lift_table(counts, GROUPS, CLASSES, ["signal"], "control", 500, np.random.default_rng(0))}
    assert cells["a"].lift == pytest.approx(3.0)
    assert cells["b"].lift == pytest.approx(0.5)
    # identical clusters : every resample gives the same lift , so the interval collapses on it
    assert cells["a"].ci_low == pytest.approx(3.0) and cells["a"].ci_high == pytest.approx(3.0)
    assert cells["a"].p == pytest.approx(1 / 500) and cells["a"].dropped == 0


def test_no_difference_gives_an_interval_around_one():
    rng = np.random.default_rng(1)
    clusters = [tuple(rng.integers(5, 30, size=4)) for _ in range(25)]
    clusters = [(a, b, a, b) for a, b, _, _ in clusters]  # signal and control identical in every cluster
    cell = lift_table(_counts(clusters), GROUPS, CLASSES, ["signal"], "control", 1000, rng)[0]
    assert cell.lift == pytest.approx(1.0)
    assert cell.ci_low <= 1.0 <= cell.ci_high


def test_weights_scale_counts():
    counts = counts_tensor(np.array([0, 0]), np.array([0, 1]), np.array([0, 0]), np.array([2.5, 1.0]), 1, 2, 2)
    assert counts[0, 0, 0] == 2.5 and counts[0, 1, 0] == 1.0


def test_bootstrap_p():
    assert bootstrap_p(np.array([0.1] * 100)) == pytest.approx(0.01)  # floored at 1 / n
    assert bootstrap_p(np.array([-1.0, 1.0] * 50)) == pytest.approx(1.0)
    assert math.isnan(bootstrap_p(np.array([])))


def test_holm_matches_the_textbook_example():
    # p = 0.01 , 0.04 , 0.03 , nan -> sorted 0.01*3 , 0.03*2 , max(0.06 , 0.04*1)
    assert holm([0.01, 0.04, 0.03, float("nan")])[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert math.isnan(holm([0.01, float("nan")])[1])


def test_jensen_shannon_bounds():
    assert jensen_shannon(np.array([1.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(0.0)
    assert jensen_shannon(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)


def test_permutation_finds_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(2)
    meeting = np.repeat(np.arange(20), 40)
    flag = np.tile(np.array([1] * 10 + [0] * 30), 20)
    strong = np.where(flag == 1, 0, 1)  # every flagged act is class 0 , every other class 1
    _, p_strong = permutation_jsd(meeting, flag, strong, 2, 200, rng)
    assert p_strong == pytest.approx(1 / 201)
    random_cls = rng.integers(0, 2, size=len(flag))
    _, p_null = permutation_jsd(meeting, flag, random_cls, 2, 200, rng)
    assert p_null > 0.05


def test_permutation_keeps_flags_inside_their_meeting():
    # meeting 0 has all the flags and all class-0 acts : any within-meeting shuffle keeps the same JSD
    meeting = np.array([0] * 10 + [1] * 10)
    flag = np.array([1, 0] * 5 + [0] * 10)
    cls = np.array([0] * 10 + [1] * 10)
    observed, p = permutation_jsd(meeting, flag, cls, 2, 50, np.random.default_rng(3))
    assert p == pytest.approx(1.0)
    assert observed > 0


def test_cohen_kappa():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"], ["a", "b"]) == pytest.approx(1.0)
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"], ["a", "b"]) == pytest.approx(0.0)
