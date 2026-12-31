"""Baselines: aleatório, popularidade, popularidade recente e categoria do cliente."""

import hashlib
from collections.abc import Sequence

import numpy as np

from features.history import TrainData
from models.base import Query, Recommender, scale_to_unit


class RandomRecommender(Recommender):
    """Ordem aleatória, determinística por (semente, cliente)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def fit(self, data: TrainData) -> "RandomRecommender":
        """Guarda o catálogo."""
        self.data = data
        return self

    def predict_scores(self, queries: Sequence[Query]) -> np.ndarray:
        """Sorteia escores uniformes por cliente."""
        rows = []
        for query in queries:
            digest = hashlib.sha256(query.customer_id.encode()).digest()
            rng = np.random.default_rng([self.seed, int.from_bytes(digest[:8], "big")])
            rows.append(rng.random(self.data.n_items))
        return np.vstack(rows)


class PopularityRecommender(Recommender):
    """Itens mais vendidos, no histórico todo ou na janela recente."""

    category_aggregation = "sum"

    def __init__(self, window_days: int | None = None) -> None:
        self.window_days = window_days

    def fit(self, data: TrainData) -> "PopularityRecommender":
        """Conta vendas; o total histórico desempata a janela recente."""
        self.data = data
        counts = data.count_items(self.window_days)
        self.scores = counts + 0.5 * scale_to_unit(data.count_items())
        return self

    def predict_scores(self, queries: Sequence[Query]) -> np.ndarray:
        """Mesmo ranking para todos."""
        return np.tile(self.scores, (len(queries), 1))


class TopCategoryRecommender(Recommender):
    """Populares recentes das categorias que o cliente mais comprou.

    Clientes novos recebem a popularidade recente (cold-start).
    """

    def __init__(self, window_days: int = 90) -> None:
        self.window_days = window_days

    def fit(self, data: TrainData) -> "TopCategoryRecommender":
        """Calcula a popularidade de desempate."""
        self.data = data
        popularity = PopularityRecommender(self.window_days).fit(data).scores
        self.popularity = scale_to_unit(popularity)
        return self

    def predict_scores(self, queries: Sequence[Query]) -> np.ndarray:
        """Soma a contagem da categoria no histórico à popularidade em [0, 1]."""
        scores = np.tile(self.popularity, (len(queries), 1))
        for row, query in enumerate(queries):
            history = self.data.histories.get(query.customer_id)
            if history:
                counts = np.bincount(
                    self.data.item_category[history], minlength=self.data.n_categories
                )
                # passo 2: qualquer compra na categoria supera o desempate por popularidade
                scores[row] += 2.0 * counts[self.data.item_category]
        return scores
