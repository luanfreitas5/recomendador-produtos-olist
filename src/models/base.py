"""Interface comum dos recomendadores."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from features.history import TrainData


@dataclass(frozen=True)
class Query:
    """Contexto de uma recomendação: cliente e UF (quando conhecida)."""

    customer_id: str
    state: str | None = None


class Recommender(ABC):
    """Base dos modelos; subclasses implementam ``fit`` e ``predict_scores``."""

    category_aggregation: str = "max"  # "sum" para escores que são contagens
    data: TrainData

    @abstractmethod
    def fit(self, data: TrainData) -> "Recommender":
        """Ajusta o modelo na janela de treino."""

    @abstractmethod
    def predict_scores(self, queries: Sequence[Query]) -> np.ndarray:
        """Retorna escores (n_consultas, n_itens); maior é melhor."""


def select_top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Seleciona as posições dos k maiores escores de cada linha, em ordem.

    Parameters
    ----------
    scores : np.ndarray
        Matriz (n, m).
    k : int
        Tamanho da lista (limitado a m).

    Returns
    -------
    np.ndarray
        Matriz (n, min(k, m)) de índices.

    Examples
    --------
    >>> select_top_k(np.array([[0.1, 0.9, 0.5]]), 2).tolist()
    [[1, 2]]
    """
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def scale_to_unit(counts: np.ndarray) -> np.ndarray:
    """Escala contagens para [0, 1], usadas como critério de desempate.

    Parameters
    ----------
    counts : np.ndarray
        Contagens não negativas.

    Returns
    -------
    np.ndarray
        Contagens divididas pelo máximo.

    Examples
    --------
    >>> scale_to_unit(np.array([0.0, 2.0, 4.0])).tolist()
    [0.0, 0.5, 1.0]
    """
    return counts / max(float(counts.max(initial=0.0)), 1.0)
