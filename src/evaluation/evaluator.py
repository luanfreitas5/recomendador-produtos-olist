"""Avaliador único para todos os modelos, com ranking completo do catálogo."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from config.settings import EvaluationConfig
from data.splitter import EvalCase
from features.history import TrainData
from metrics.beyond_accuracy import (
    calculate_coverage,
    calculate_diversity,
    calculate_novelty,
    calculate_popularity_bias,
)
from metrics.confidence import calculate_interval
from metrics.ranking import calculate_ranking_metrics
from models.base import Recommender, select_top_k


@dataclass(frozen=True)
class EvaluationResult:
    """Resultado de um modelo.

    Attributes
    ----------
    per_user : dict[str, np.ndarray]
        Métricas por usuário, ex.: ``product_ndcg_at_10``.
    summary : dict[str, dict[str, float]]
        Média e intervalo de cada métrica, geral e por tipo de cliente.
    beyond : dict[str, float]
        Cobertura, diversidade, novidade e viés de popularidade em ``primary_k``.
    top_items : np.ndarray
        Listas recomendadas (n_casos, max_k).
    """

    per_user: dict[str, np.ndarray]
    summary: dict[str, dict[str, float]]
    beyond: dict[str, float]
    top_items: np.ndarray


def aggregate_categories(
    scores: np.ndarray, item_category: np.ndarray, n_categories: int, how: str
) -> np.ndarray:
    """Converte escores de itens em escores de categorias.

    Parameters
    ----------
    scores : np.ndarray
        Matriz (n_usuarios, n_itens).
    item_category : np.ndarray
        Categoria de cada item.
    n_categories : int
        Quantidade de categorias; todas com ao menos um item.
    how : str
        ``"sum"`` (contagens) ou ``"max"`` (similaridades e escores de ranking).

    Returns
    -------
    np.ndarray
        Matriz (n_usuarios, n_categorias).

    Examples
    --------
    >>> aggregate_categories(np.array([[1.0, 2.0, 5.0]]), np.array([0, 0, 1]), 2, "sum").tolist()
    [[3.0, 5.0]]
    """
    order = np.argsort(item_category, kind="stable")
    starts = np.searchsorted(item_category[order], np.arange(n_categories))
    reducer = np.add if how == "sum" else np.maximum
    return reducer.reduceat(scores[:, order], starts, axis=1)


def _recommend_batches(
    model: Recommender, cases: Sequence[EvalCase], config: EvaluationConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Gera as listas de produtos e de categorias em lotes."""
    data = model.data
    max_k = max(config.k_values)
    top_items, top_categories = [], []
    for start in range(0, len(cases), config.batch_size):
        batch = cases[start : start + config.batch_size]
        scores = model.predict_scores([case.query for case in batch])
        categories = aggregate_categories(
            scores, data.item_category, data.n_categories, model.category_aggregation
        )
        if config.exclude_seen:
            for row, case in enumerate(batch):
                scores[row, data.histories.get(case.query.customer_id, [])] = -np.inf
        top_items.append(select_top_k(scores, max_k))
        top_categories.append(select_top_k(categories, max_k))
    return np.vstack(top_items), np.vstack(top_categories)


def _compute_user_metrics(
    top_items: np.ndarray,
    top_categories: np.ndarray,
    cases: Sequence[EvalCase],
    k_values: Sequence[int],
) -> dict[str, np.ndarray]:
    """Métricas de ranking por usuário, em nível de produto e de categoria."""
    levels = {
        "product": (
            top_items,
            [c.relevant_items for c in cases],
            [c.n_relevant_items for c in cases],
        ),
        "category": (
            top_categories,
            [c.relevant_categories for c in cases],
            [c.n_relevant_categories for c in cases],
        ),
    }
    per_user: dict[str, np.ndarray] = {}
    for k in k_values:
        for level, (top, relevant, totals) in levels.items():
            metrics = calculate_ranking_metrics(top, relevant, totals, k)
            per_user |= {f"{level}_{name}_at_{k}": values for name, values in metrics.items()}
    return per_user


def _summarize_segments(
    per_user: dict[str, np.ndarray],
    warm: np.ndarray,
    config: EvaluationConfig,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Média e intervalo bootstrap de cada métrica, geral e por tipo de cliente."""
    summary: dict[str, dict[str, float]] = {}
    for segment, mask in {"all": np.ones_like(warm), "warm": warm, "cold": ~warm}.items():
        if not mask.any():
            continue
        for name, values in per_user.items():
            mean, low, high = calculate_interval(
                values[mask], config.n_bootstrap, config.confidence_level, seed
            )
            summary[f"{segment}/{name}"] = {
                "mean": mean,
                "low": low,
                "high": high,
                "n": int(mask.sum()),
            }
    return summary


def _compute_beyond_accuracy(top: np.ndarray, data: TrainData) -> dict[str, float]:
    """Cobertura, diversidade, novidade e viés de popularidade das listas."""
    counts = data.count_items()
    return {
        "coverage": calculate_coverage(top, data.n_items),
        "diversity": calculate_diversity(top, data.item_category),
        "novelty": calculate_novelty(top, counts),
        **calculate_popularity_bias(top, counts),
    }


def evaluate_model(
    model: Recommender,
    cases: Sequence[EvalCase],
    config: EvaluationConfig,
    seed: int = 42,
) -> EvaluationResult:
    """Avalia um modelo ajustado nos casos do próximo pedido.

    Parameters
    ----------
    model : Recommender
        Modelo já ajustado.
    cases : Sequence[EvalCase]
        Casos de avaliação.
    config : EvaluationConfig
        Valores de k e parâmetros do bootstrap.
    seed : int, optional
        Semente do bootstrap, by default 42.

    Returns
    -------
    EvaluationResult
        Métricas por usuário, resumo e métricas além da acurácia.

    Raises
    ------
    ValueError
        Se não houver casos.

    Examples
    --------
    >>> result = evaluate_model(model, cases, settings.evaluation)  # doctest: +SKIP
    """
    if not cases:
        raise ValueError("Janela de avaliação sem pedidos")
    top_items, top_categories = _recommend_batches(model, cases, config)
    per_user = _compute_user_metrics(top_items, top_categories, cases, config.k_values)
    warm = np.array([case.is_warm for case in cases])
    return EvaluationResult(
        per_user,
        _summarize_segments(per_user, warm, config, seed),
        _compute_beyond_accuracy(top_items[:, : config.primary_k], model.data),
        top_items,
    )
