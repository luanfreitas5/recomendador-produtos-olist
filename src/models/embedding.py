"""Similaridade entre o perfil do cliente e os itens, via embeddings de avaliações."""

from collections.abc import Sequence

import numpy as np

from features.embeddings import build_index, build_item_matrix, normalize_rows
from features.history import TrainData
from models.base import Query, Recommender, scale_to_unit


class EmbeddingRecommender(Recommender):
    """Recupera com FAISS os itens próximos da média dos itens já comprados.

    Clientes novos recebem a popularidade recente.
    """

    def __init__(self, n_retrieve: int = 100, window_days: int = 30) -> None:
        self.n_retrieve = n_retrieve
        self.window_days = window_days

    def fit(self, data: TrainData) -> "EmbeddingRecommender":
        """Agrega os embeddings por item e indexa."""
        self.data = data
        self.item_matrix = build_item_matrix(data)
        self.index = build_index(self.item_matrix)
        self.fallback = scale_to_unit(data.count_items(self.window_days))
        return self

    def build_profile(self, history: list[int]) -> np.ndarray:
        """Média normalizada dos vetores dos itens do histórico."""
        return normalize_rows(self.item_matrix[history].mean(axis=0, keepdims=True))

    def predict_scores(self, queries: Sequence[Query]) -> np.ndarray:
        """Vizinhos recebem o cosseno; os demais ficam abaixo, por popularidade."""
        scores = np.tile(self.fallback - 10.0, (len(queries), 1))
        n_retrieve = min(self.n_retrieve, self.data.n_items)
        for row, query in enumerate(queries):
            history = self.data.histories.get(query.customer_id)
            if history:
                similarity, neighbors = self.index.search(self.build_profile(history), n_retrieve)
                scores[row, neighbors[0]] = similarity[0] + 1e-6 * self.fallback[neighbors[0]]
        return scores
