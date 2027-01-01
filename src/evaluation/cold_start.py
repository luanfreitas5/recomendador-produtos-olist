"""Simulação de produtos novos.

O Olist não informa a data de cadastro dos produtos, então um produto realmente novo
não pode ser candidato sem usar informação do futuro. A simulação oculta vendas e
avaliações de uma amostra de produtos conhecidos, mantendo apenas a categoria.
"""

from datetime import datetime

import numpy as np
import polars as pl

from config.settings import Settings
from data.splitter import EvalCase, build_eval_cases
from features.history import TrainData, build_train_data
from metrics.ranking import calculate_ranking_metrics
from models.base import select_top_k
from models.factory import create_model


def _build_masked_data(
    interactions: pl.DataFrame,
    reviews: pl.DataFrame,
    review_vectors: np.ndarray,
    cutoff: datetime,
    settings: Settings,
) -> tuple[pl.DataFrame, TrainData, set[int]]:
    """Oculta vendas e avaliações de uma amostra de produtos, mantendo a categoria."""
    full = build_train_data(interactions, reviews, review_vectors, cutoff)
    rng = np.random.default_rng(settings.seed)
    n_hidden = int(full.n_items * settings.evaluation.cold_item_fraction)
    hidden = [full.item_ids[i] for i in rng.choice(full.n_items, n_hidden, replace=False)]
    new_items = full.interactions.filter(pl.col("product_id").is_in(hidden)).select(
        "product_id", "category"
    )
    # Oculta as vendas apenas do treino; a janela de teste permanece intacta.
    masked = interactions.filter(
        ~((pl.col("timestamp") < cutoff) & pl.col("product_id").is_in(hidden))
    )
    keep = (~reviews["product_id"].is_in(hidden)).to_numpy()
    data = build_train_data(
        masked, reviews.filter(pl.Series(keep)), review_vectors[keep], cutoff, new_items
    )
    return masked, data, {data.item_index[item] for item in hidden}


def _compute_recall(
    cases: list[EvalCase],
    hidden_index: set[int],
    data: TrainData,
    settings: Settings,
    best_params: dict[str, dict[str, int | float]],
) -> dict[str, float]:
    """Recall@k de cada modelo considerando apenas os produtos ocultados."""
    k = settings.evaluation.primary_k
    relevant = [frozenset(case.relevant_items & hidden_index) for case in cases]
    result = {}
    for name in ("popularity_recent", "embedding"):
        model = create_model(name, best_params.get(name, {}), settings).fit(data)
        top = select_top_k(model.predict_scores([case.query for case in cases]), k)
        metrics = calculate_ranking_metrics(top, relevant, [len(r) for r in relevant], k)
        result[f"{name}_recall_at_{k}"] = float(metrics["recall"].mean())
    return result


def evaluate_item_cold_start(
    interactions: pl.DataFrame,
    reviews: pl.DataFrame,
    review_vectors: np.ndarray,
    cutoff: datetime,
    end: datetime,
    *,
    settings: Settings,
    best_params: dict[str, dict[str, int | float]],
) -> dict[str, float]:
    """Compara recall@k em produtos ocultados: popularidade recente x embeddings.

    Parameters
    ----------
    interactions : pl.DataFrame
        Todas as interações.
    reviews : pl.DataFrame
        Todas as avaliações.
    review_vectors : np.ndarray
        Embeddings alinhados com ``reviews``.
    cutoff : datetime
        Corte de teste.
    end : datetime
        Fim da janela.
    settings : Settings
        Configuração do projeto.
    best_params : dict[str, dict[str, int | float]]
        Parâmetros escolhidos na validação.

    Returns
    -------
    dict[str, float]
        Número de casos e recall@k de cada modelo restrito aos produtos ocultados.
        A avaliação considera apenas clientes com histórico, únicos personalizáveis.

    Examples
    --------
    >>> evaluate_item_cold_start(...)  # doctest: +SKIP
    """
    masked, data, hidden_index = _build_masked_data(
        interactions, reviews, review_vectors, cutoff, settings
    )
    cases = [
        case
        for case in build_eval_cases(masked, data, end)
        if case.is_warm and case.relevant_items & hidden_index
    ]
    result = {"n_cases": float(len(cases)), "n_hidden_items": float(len(hidden_index))}
    if cases:
        result |= _compute_recall(cases, hidden_index, data, settings, best_params)
    return result
