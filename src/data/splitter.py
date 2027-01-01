"""Casos de avaliação: o próximo pedido de cada cliente após o corte."""

from dataclasses import dataclass
from datetime import datetime

import polars as pl

from features.history import TrainData
from models.base import Query


@dataclass(frozen=True)
class EvalCase:
    """Próximo pedido de um cliente.

    Attributes
    ----------
    query : Query
        Contexto da recomendação.
    relevant_items : frozenset[int]
        Itens do pedido que existem no catálogo de treino.
    n_relevant_items : int
        Total de itens do pedido, incluindo produtos novos (contam como erro).
    relevant_categories : frozenset[int]
        Categorias do pedido conhecidas no treino.
    n_relevant_categories : int
        Total de categorias do pedido.
    is_warm : bool
        Se o cliente tem histórico antes do corte.
    """

    query: Query
    relevant_items: frozenset[int]
    n_relevant_items: int
    relevant_categories: frozenset[int]
    n_relevant_categories: int
    is_warm: bool


def _find_next_orders(interactions: pl.DataFrame, cutoff: datetime, end: datetime) -> pl.DataFrame:
    """Primeiro pedido de cada cliente em ``[cutoff, end)``, em ordem cronológica."""
    window = interactions.filter(
        (pl.col("timestamp") >= cutoff) & (pl.col("timestamp") < end)
    ).sort("timestamp", "order_id")
    first_orders = window.group_by("customer_id", maintain_order=True).agg(
        pl.col("order_id").first()
    )
    return (
        window.join(first_orders, ["customer_id", "order_id"], how="semi")
        .group_by("customer_id", maintain_order=True)
        .agg(pl.col("state").first(), pl.col("product_id"), pl.col("category"))
    )


def _index_items(
    customer_id: str, products: list[str], data: TrainData, exclude_seen: bool
) -> list[int | None]:
    """Índices dos itens do pedido; ``None`` marca produto fora do catálogo de treino."""
    items = [data.item_index.get(product_id) for product_id in products]
    if not exclude_seen:
        return items
    seen = set(data.histories.get(customer_id, []))
    return [item for item in items if item is None or item not in seen]


def build_eval_cases(
    interactions: pl.DataFrame,
    data: TrainData,
    end: datetime,
    exclude_seen: bool = False,
) -> list[EvalCase]:
    """Monta um caso por cliente com o primeiro pedido em ``[cutoff, end)``.

    Parameters
    ----------
    interactions : pl.DataFrame
        Todas as interações.
    data : TrainData
        Janela de treino; define o corte e o catálogo.
    end : datetime
        Fim exclusivo da janela de avaliação.
    exclude_seen : bool, optional
        Remove dos relevantes os itens já comprados, by default False.

    Returns
    -------
    list[EvalCase]
        Casos em ordem cronológica; nunca inclui linhas anteriores ao corte.

    Examples
    --------
    >>> cases = build_eval_cases(interactions, data, end)  # doctest: +SKIP
    """
    next_orders = _find_next_orders(interactions, data.cutoff, end)
    category_index = {name: code for code, name in enumerate(data.category_names)}

    cases = []
    for customer_id, state, products, categories in next_orders.iter_rows():
        items = _index_items(customer_id, products, data, exclude_seen)
        if not items:
            continue
        cases.append(
            EvalCase(
                query=Query(customer_id, state),
                relevant_items=frozenset(item for item in items if item is not None),
                n_relevant_items=len(items),
                relevant_categories=frozenset(
                    category_index[c] for c in categories if c in category_index
                ),
                n_relevant_categories=len(set(categories)),
                is_warm=customer_id in data.histories,
            )
        )
    return cases
