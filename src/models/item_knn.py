"""Vizinhança item-item: cosseno de coocorrência com encolhimento."""

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

from features.history import TrainData
from models.base import Query, Recommender, scale_to_unit


class ItemKNNRecommender(Recommender):
    """Recomenda itens comprados pelos mesmos clientes que compraram o histórico."""

    def __init__(self, n_neighbors: int = 50, shrinkage: float = 10.0, window_days: int = 30):
        self.n_neighbors = n_neighbors
        self.shrinkage = shrinkage
        self.window_days = window_days

    def fit(self, data: TrainData) -> "ItemKNNRecommender":
        """Monta a matriz de similaridade a partir dos históricos."""
        self.data = data
        rows = [row for row, items in enumerate(data.histories.values()) for _ in items]
        cols = [item for items in data.histories.values() for item in items]
        matrix = sp.csr_matrix(
            (np.ones(len(cols)), (rows, cols)), shape=(len(data.histories), data.n_items)
        )
        matrix.data[:] = 1.0
        cooc = (matrix.T @ matrix).tocsr()
        cooc.setdiag(0)
        cooc.eliminate_zeros()
        norm = np.sqrt(np.asarray(matrix.sum(axis=0)).ravel())
        coo = cooc.tocoo()
        values = coo.data / (norm[coo.row] * norm[coo.col])
        values *= coo.data / (coo.data + self.shrinkage)
        similarity = sp.csr_matrix((values, (coo.row, coo.col)), shape=cooc.shape)
        self.similarity = self._prune_neighbors(similarity)
        self.fallback = scale_to_unit(data.count_items(self.window_days))
        return self

    def _prune_neighbors(self, similarity: sp.csr_matrix) -> sp.csr_matrix:
        """Mantém apenas os top-k vizinhos de cada item."""
        for item in range(similarity.shape[0]):  # pyright: ignore[reportOptionalSubscript]
            values = similarity.data[similarity.indptr[item] : similarity.indptr[item + 1]]
            if len(values) > self.n_neighbors:
                values[np.argsort(-values)[self.n_neighbors :]] = 0.0
        similarity.eliminate_zeros()
        return similarity

    def predict_scores(self, queries: Sequence[Query]) -> np.ndarray:
        """Soma as similaridades; sem vizinhos, vale a popularidade recente."""
        scores = np.tile(1e-9 * self.fallback, (len(queries), 1))
        for row, query in enumerate(queries):
            history = self.data.histories.get(query.customer_id)
            if history:
                scores[row] += np.asarray(self.similarity[sorted(set(history))].sum(axis=0)).ravel()
        return scores
