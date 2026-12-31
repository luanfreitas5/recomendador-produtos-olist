"""Métricas de ranking por usuário."""

from collections.abc import Sequence

import numpy as np


def calculate_ranking_metrics(
    top: np.ndarray,
    relevant: Sequence[frozenset[int]],
    n_relevant: Sequence[int],
    k: int,
) -> dict[str, np.ndarray]:
    """Calcula recall, NDCG, MAP e hit rate em k.

    O denominador é ``min(k, n_relevantes)``; relevantes fora do catálogo entram
    em ``n_relevant`` e, portanto, contam como erro.

    Parameters
    ----------
    top : np.ndarray
        Matriz (n_usuarios, >=k) com os índices recomendados em ordem.
    relevant : Sequence[frozenset[int]]
        Índices relevantes por usuário.
    n_relevant : Sequence[int]
        Total de relevantes por usuário.
    k : int
        Tamanho da lista.

    Returns
    -------
    dict[str, np.ndarray]
        ``recall``, ``ndcg``, ``map`` e ``hit``, um valor por usuário.

    Raises
    ------
    ValueError
        Se algum usuário não tiver relevantes.

    Examples
    --------
    >>> m = calculate_ranking_metrics(np.array([[1, 2]]), [frozenset({2})], [1], k=2)
    >>> float(m["recall"][0]), float(m["map"][0])
    (1.0, 0.5)
    """
    totals = np.asarray(n_relevant)
    if (totals <= 0).any():
        raise ValueError("Há usuários sem itens relevantes")
    top = top[:, :k]
    hits = np.array(
        [
            [item in wanted for item in row]
            for row, wanted in zip(top.tolist(), relevant, strict=True)
        ],
        dtype=float,
    ).reshape(top.shape)
    positions = np.arange(1, top.shape[1] + 1)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    denominator = np.minimum(k, totals)
    ideal = np.cumsum(discounts)[denominator - 1]
    precision = np.cumsum(hits, axis=1) / positions
    return {
        "recall": hits.sum(axis=1) / denominator,
        "ndcg": (hits * discounts[: top.shape[1]]).sum(axis=1) / ideal,
        "map": (precision * hits).sum(axis=1) / denominator,
        "hit": (hits.sum(axis=1) > 0).astype(float),
    }
