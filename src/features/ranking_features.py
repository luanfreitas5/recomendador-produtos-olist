"""Candidatos e atributos do ranqueador híbrido."""

from dataclasses import dataclass, field

import numpy as np
import polars as pl
import scipy.sparse as sp

from features.embeddings import normalize_rows
from features.history import TrainData

FEATURE_NAMES = (
    "pop_recent",
    "pop_total",
    "pop_state",
    "category_pop_recent",
    "user_category_count",
    "knn_score",
    "embedding_similarity",
    "item_price",
    "item_review_score",
    "item_review_count",
    "history_length",
)


@dataclass
class FeatureBuilder:
    """Pré-calcula estatísticas de itens e gera a matriz de atributos por consulta.

    Parameters
    ----------
    data : TrainData
        Janela de treino.
    item_matrix : np.ndarray
        Embeddings por item.
    similarity : sp.csr_matrix
        Matriz esparsa item-item do item-kNN.
    window_days : int
        Janela da popularidade recente.
    n_candidates : int
        Candidatos por fonte.
    """

    data: TrainData
    item_matrix: np.ndarray
    similarity: sp.csr_matrix
    window_days: int
    n_candidates: int
    _state_cache: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Calcula as estatísticas que não dependem do cliente."""
        data = self.data
        self.pop_recent = data.count_items(self.window_days)
        self.pop_total = data.count_items()
        category_totals = np.bincount(
            data.item_category, weights=self.pop_recent, minlength=data.n_categories
        )
        self.category_pop = category_totals[data.item_category]
        self.price = self._align(
            data.interactions.group_by("product_id").agg(pl.col("price").mean())
        )
        self.review_score = self._align(
            data.reviews.group_by("product_id").agg(pl.col("score").mean())
        )
        self.review_count = self._align(data.reviews.group_by("product_id").len())

    def _align(self, frame: pl.DataFrame) -> np.ndarray:
        """Alinha uma agregação (produto, valor) ao catálogo; ausentes viram NaN."""
        values = np.full(self.data.n_items, np.nan)
        for product_id, value in frame.rows():
            values[self.data.item_index[product_id]] = value
        return values

    def _count_state(self, state: str | None) -> np.ndarray:
        """Popularidade na UF, com cache."""
        if state is None:
            return self.pop_total
        if state not in self._state_cache:
            self._state_cache[state] = self.data.count_items(state=state)
        return self._state_cache[state]

    def _select_best(self, scores: np.ndarray) -> np.ndarray:
        """Posições dos candidatos com maior escore positivo."""
        positive = np.flatnonzero(scores > 0)
        order = np.argsort(-scores[positive], kind="stable")[: self.n_candidates]
        return positive[order]

    def build_candidates(
        self, customer_id: str, state: str | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Une os candidatos de todas as fontes e calcula seus atributos.

        Clientes sem histórico usam apenas popularidade (global recente e da UF).

        Parameters
        ----------
        customer_id : str
            Cliente.
        state : str | None
            UF, quando conhecida.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Índices dos candidatos e matriz (n_candidatos, n_atributos).

        Examples
        --------
        >>> items, matrix = builder.build_candidates("c1", "SP")  # doctest: +SKIP
        """
        data = self.data
        history = data.histories.get(customer_id, [])
        pop_state = self._count_state(state)
        knn = np.zeros(data.n_items)
        embedding = np.full(data.n_items, np.nan)
        category_counts = np.zeros(data.n_categories)
        sources = [
            self._select_best(self.pop_recent + 1e-6 * self.pop_total),
            self._select_best(pop_state),
        ]
        if history:
            category_counts = np.bincount(
                data.item_category[history], minlength=data.n_categories
            ).astype(float)
            knn = np.asarray(self.similarity[sorted(set(history))].sum(axis=0)).ravel()
            profile = normalize_rows(self.item_matrix[history].mean(axis=0, keepdims=True))[0]
            embedding = self.item_matrix @ profile
            in_category = category_counts[data.item_category] > 0
            sources += [
                np.array(history),
                self._select_best(in_category * (self.pop_recent + 1e-6 * self.pop_total)),
                self._select_best(knn),
                self._select_best(embedding),
            ]
        items = np.unique(np.concatenate(sources)).astype(int)
        matrix = np.column_stack(
            [
                self.pop_recent[items],
                self.pop_total[items],
                pop_state[items],
                self.category_pop[items],
                category_counts[data.item_category[items]],
                knn[items],
                embedding[items],
                self.price[items],
                self.review_score[items],
                self.review_count[items],
                np.full(len(items), len(history)),
            ]
        )
        return items, matrix
