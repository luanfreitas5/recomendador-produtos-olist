"""Janela de treino: catálogo, históricos e contagens anteriores ao corte.

Tudo o que um modelo ajusta sai de :class:`TrainData`; concentrar o filtro temporal
aqui evita vazamento espalhado pelo código.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl


@dataclass(frozen=True)
class TrainData:
    """Dados visíveis no instante ``cutoff``.

    Attributes
    ----------
    interactions : pl.DataFrame
        Compras com ``timestamp < cutoff``.
    reviews : pl.DataFrame
        Avaliações com ``available_at < cutoff`` de produtos do catálogo.
    review_vectors : np.ndarray
        Embeddings alinhados linha a linha com ``reviews``.
    cutoff : datetime
        Instante do corte.
    item_ids : list[str]
        Catálogo recomendável, em ordem estável.
    item_index : dict[str, int]
        Produto para posição no catálogo.
    item_category : np.ndarray
        Código da categoria de cada item.
    category_names : list[str]
        Nomes das categorias, na ordem dos códigos.
    histories : dict[str, list[int]]
        Cliente para itens comprados (com repetição).
    """

    interactions: pl.DataFrame
    reviews: pl.DataFrame
    review_vectors: np.ndarray
    cutoff: datetime
    item_ids: list[str]
    item_index: dict[str, int]
    item_category: np.ndarray
    category_names: list[str]
    histories: dict[str, list[int]]

    @property
    def n_items(self) -> int:
        """Tamanho do catálogo."""
        return len(self.item_ids)

    @property
    def n_categories(self) -> int:
        """Quantidade de categorias."""
        return len(self.category_names)

    def count_items(self, window_days: int | None = None, state: str | None = None) -> np.ndarray:
        """Unidades vendidas por item, opcionalmente por janela recente e UF.

        Parameters
        ----------
        window_days : int | None, optional
            Considera apenas os últimos dias antes do corte, by default None.
        state : str | None, optional
            Restringe a uma UF, by default None.

        Returns
        -------
        np.ndarray
            Contagem alinhada ao catálogo.

        Examples
        --------
        >>> data.count_items(window_days=30)  # doctest: +SKIP
        """
        frame = self.interactions
        if window_days is not None:
            frame = frame.filter(pl.col("timestamp") >= self.cutoff - timedelta(days=window_days))
        if state is not None:
            frame = frame.filter(pl.col("state") == state)
        counts = np.zeros(self.n_items)
        for product_id, total in frame.group_by("product_id").agg(pl.col("quantity").sum()).rows():
            counts[self.item_index[product_id]] = total
        return counts


def build_train_data(
    interactions: pl.DataFrame,
    reviews: pl.DataFrame,
    review_vectors: np.ndarray,
    cutoff: datetime,
    new_items: pl.DataFrame | None = None,
) -> TrainData:
    """Aplica o corte temporal e monta catálogo e históricos.

    Parameters
    ----------
    interactions : pl.DataFrame
        Todas as interações.
    reviews : pl.DataFrame
        Todas as avaliações.
    review_vectors : np.ndarray
        Embeddings alinhados com ``reviews``.
    cutoff : datetime
        Somente eventos estritamente anteriores são usados.
    new_items : pl.DataFrame | None, optional
        Produtos recém-cadastrados sem vendas (``product_id``, ``category``), by default None.

    Returns
    -------
    TrainData
        Janela de treino.

    Raises
    ------
    ValueError
        Se não houver interações antes do corte ou os vetores estiverem desalinhados.

    Examples
    --------
    >>> data = build_train_data(interactions, reviews, vectors, cutoff)  # doctest: +SKIP
    """
    if reviews.height != len(review_vectors):
        raise ValueError("review_vectors deve ter uma linha por avaliação")
    train = interactions.filter(pl.col("timestamp") < cutoff)
    if train.is_empty():
        raise ValueError(f"Nenhuma interação antes de {cutoff}")

    catalog = train.select("product_id", "category")
    if new_items is not None:
        catalog = pl.concat([catalog, new_items.select("product_id", "category")])
    catalog = catalog.unique("product_id", keep="first", maintain_order=True).sort("product_id")

    item_ids = catalog["product_id"].to_list()
    item_index = {item: position for position, item in enumerate(item_ids)}
    category_names = sorted(catalog["category"].unique().to_list())
    category_index = {name: code for code, name in enumerate(category_names)}
    item_category = np.array([category_index[c] for c in catalog["category"].to_list()])

    mask = ((reviews["available_at"] < cutoff) & reviews["product_id"].is_in(item_ids)).to_numpy()

    histories: dict[str, list[int]] = {}
    for customer_id, product_id in train.select("customer_id", "product_id").iter_rows():
        histories.setdefault(customer_id, []).append(item_index[product_id])

    return TrainData(
        interactions=train,
        reviews=reviews.filter(pl.Series(mask)),
        review_vectors=review_vectors[mask],
        cutoff=cutoff,
        item_ids=item_ids,
        item_index=item_index,
        item_category=item_category,
        category_names=category_names,
        histories=histories,
    )
