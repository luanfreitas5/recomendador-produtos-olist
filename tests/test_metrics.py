"""Métricas conferidas à mão e invariantes."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from metrics.beyond_accuracy import (
    calculate_coverage,
    calculate_diversity,
    calculate_popularity_bias,
)
from metrics.confidence import calculate_interval, compare_paired
from metrics.ranking import calculate_ranking_metrics


@pytest.mark.smoke
def test_ranking_metrics_hand_computed():
    metrics = calculate_ranking_metrics(np.array([[5, 7, 9]]), [frozenset({7})], [2], k=3)
    assert metrics["recall"][0] == pytest.approx(0.5)  # 1 de 2 (um é produto novo)
    assert metrics["ndcg"][0] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    assert metrics["map"][0] == pytest.approx(0.25)
    assert metrics["hit"][0] == 1.0


def test_ranking_metrics_reject_user_without_relevant():
    with pytest.raises(ValueError, match="relevantes"):
        calculate_ranking_metrics(np.array([[1]]), [frozenset()], [0], k=1)


@given(
    top=st.lists(st.integers(0, 20), min_size=5, max_size=5, unique=True),
    relevant=st.sets(st.integers(0, 20), min_size=1, max_size=8),
)
def test_ranking_metrics_stay_in_unit_interval(top, relevant):
    metrics = calculate_ranking_metrics(
        np.array([top]), [frozenset(relevant)], [len(relevant)], k=5
    )
    for values in metrics.values():
        assert 0.0 <= values[0] <= 1.0 + 1e-9


def test_beyond_accuracy_extremes():
    same = np.array([[0, 1]])
    assert calculate_diversity(same, np.array([3, 3])) == 0.0
    assert calculate_coverage(same, 4) == 0.5
    concentrated = calculate_popularity_bias(np.array([[0]] * 10), np.array([5.0, 1, 1, 1]))
    assert concentrated["head_share"] == 1.0
    assert concentrated["gini"] == pytest.approx(0.75)


def test_bootstrap_interval_contains_mean_and_is_seeded():
    values = np.random.default_rng(0).random(200)
    mean, low, high = calculate_interval(values, n_boot=200)
    assert low <= mean <= high
    assert calculate_interval(values, n_boot=200) == (mean, low, high)


def test_paired_comparison_requires_same_users():
    with pytest.raises(ValueError, match="pareada"):
        compare_paired(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="bootstrap"):
        calculate_interval(np.array([]))
