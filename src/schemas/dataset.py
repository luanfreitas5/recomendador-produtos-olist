"""Contratos de dados das tabelas da camada silver."""

import pandera.polars as pa
import polars as pl


class InteractionSchema(pa.DataFrameModel):
    """Uma linha por par (pedido, produto)."""

    customer_id: str
    order_id: str
    product_id: str
    category: str
    state: str = pa.Field(str_length={"min_value": 2, "max_value": 2})
    timestamp: pl.Datetime
    price: float = pa.Field(ge=0)
    quantity: int = pa.Field(ge=1)

    class Config:
        """Rejeita colunas inesperadas e pares duplicados."""

        strict = True
        unique = ["order_id", "product_id"]  # noqa: RUF012


class ReviewSchema(pa.DataFrameModel):
    """Uma avaliação atribuída a um produto (pedidos de produto único)."""

    product_id: str
    available_at: pl.Datetime
    score: int = pa.Field(ge=1, le=5)
    text: str

    class Config:
        """Rejeita colunas inesperadas."""

        strict = True
