"""Contratos de dados e ausência de vazamento temporal."""

from datetime import date, datetime

import polars as pl
import pytest
from pydantic import ValidationError

from config.settings import SplitConfig
from conftest import CUTOFF
from data.splitter import build_eval_cases
from features.history import build_train_data


def test_preparation_drops_canceled_and_fills_category(silver):
    interactions, reviews = silver
    assert "o0" not in interactions["order_id"].to_list()
    assert "sem_categoria" in interactions["category"].unique().to_list()
    assert reviews["score"].is_between(1, 5).all()


@pytest.mark.smoke
def test_split_config_rejects_unordered_dates():
    with pytest.raises(ValidationError):
        SplitConfig(
            val_cutoff=date(2018, 6, 1), test_cutoff=date(2018, 3, 1), test_end=date(2018, 9, 1)
        )


def test_train_window_has_nothing_from_the_future(train_data):
    assert train_data.interactions["timestamp"].max() < CUTOFF
    assert train_data.reviews["available_at"].max() < CUTOFF
    assert len(train_data.review_vectors) == train_data.reviews.height


def test_eval_cases_are_one_per_customer_after_cutoff(silver, train_data):
    cases = build_eval_cases(silver[0], train_data, datetime(2018, 9, 1))
    customers = [case.query.customer_id for case in cases]
    assert len(customers) == len(set(customers))
    assert all(case.n_relevant_items >= len(case.relevant_items) for case in cases)
    assert any(case.is_warm for case in cases)
    assert any(not case.is_warm for case in cases)


def test_exclude_seen_removes_repurchases(silver, train_data):
    cases = build_eval_cases(silver[0], train_data, datetime(2018, 9, 1), exclude_seen=True)
    for case in cases:
        seen = set(train_data.histories.get(case.query.customer_id, []))
        assert not case.relevant_items & seen


def test_empty_window_raises(silver, vectors):
    with pytest.raises(ValueError, match="Nenhuma interação"):
        build_train_data(silver[0], silver[1], vectors, datetime(2000, 1, 1))


def test_new_items_enter_catalog_without_sales(silver, vectors):
    new_items = pl.DataFrame({"product_id": ["novo"], "category": ["categoria_0"]})
    data = build_train_data(silver[0], silver[1], vectors, CUTOFF, new_items)
    assert data.count_items()[data.item_index["novo"]] == 0
