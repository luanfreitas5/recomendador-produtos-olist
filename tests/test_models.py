"""Comportamento esperado dos modelos, inclusive em cold-start."""

import numpy as np
import pytest

from conftest import FakeEncoder
from features.embeddings import build_item_matrix, compute_review_vectors
from models.base import Query, select_top_k
from models.factory import create_model

MODELS = (
    "random",
    "popularity",
    "popularity_recent",
    "top_category",
    "item_knn",
    "embedding",
    "hybrid",
)
NEW_CUSTOMER = Query("cliente-novo", "SP")


@pytest.mark.parametrize("name", MODELS)
def test_models_score_whole_catalog_for_new_and_known(name, train_data, settings):
    params: dict[str, int | float] = {"n_estimators": 10} if name == "hybrid" else {}
    model = create_model(name, params, settings).fit(train_data)
    known = Query(next(iter(train_data.histories)), "RJ")
    scores = model.predict_scores([known, NEW_CUSTOMER])
    assert scores.shape == (2, train_data.n_items)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores, model.predict_scores([known, NEW_CUSTOMER]))


def test_new_customer_gets_recent_popularity(train_data, settings):
    popular = create_model("popularity_recent", {"window_days": 30}, settings).fit(train_data)
    category = create_model("top_category", {"window_days": 30}, settings).fit(train_data)
    np.testing.assert_array_equal(
        select_top_k(popular.predict_scores([NEW_CUSTOMER]), 3),
        select_top_k(category.predict_scores([NEW_CUSTOMER]), 3),
    )


def test_top_category_prefers_customer_history(train_data, settings):
    customer, history = next(iter(train_data.histories.items()))
    model = create_model("top_category", {}, settings).fit(train_data)
    top = select_top_k(model.predict_scores([Query(customer)]), 1)[0, 0]
    assert train_data.item_category[top] in train_data.item_category[history]


def test_item_matrix_is_unit_norm(train_data):
    matrix = build_item_matrix(train_data)
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=1e-5)


def test_review_vectors_are_cached(tmp_path):
    first = compute_review_vectors(["bom", ""], "fake", tmp_path, encoder=FakeEncoder())
    again = compute_review_vectors(["bom", ""], "fake", tmp_path, encoder=None)
    np.testing.assert_array_equal(first, again)
    assert not first[1].any()
    with pytest.raises(ValueError, match="texto"):
        compute_review_vectors([""], "fake", tmp_path, encoder=FakeEncoder())


def test_unknown_model_raises(settings):
    with pytest.raises(ValueError, match="desconhecido"):
        create_model("als", {}, settings)
