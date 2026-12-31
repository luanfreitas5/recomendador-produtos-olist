"""Transforma os CSVs brutos em tabelas da camada silver validadas."""

import logging
from pathlib import Path

import polars as pl

from schemas.dataset import InteractionSchema, ReviewSchema

logger = logging.getLogger(__name__)

DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
INVALID_STATUS = ("canceled", "unavailable")
UNKNOWN_CATEGORY = "sem_categoria"


def _read_csv(snapshot_dir: Path, name: str) -> pl.DataFrame:
    """Lê um CSV do snapshot com todas as colunas como texto."""
    return pl.read_csv(snapshot_dir / f"olist_{name}_dataset.csv", infer_schema=False)


def _parse_datetime(column: str) -> pl.Expr:
    """Converte uma coluna de texto em data e hora."""
    return pl.col(column).str.to_datetime(DATETIME_FORMAT)


def build_interactions(snapshot_dir: Path) -> pl.DataFrame:
    """Monta a tabela de interações (pedido, produto).

    O cliente é identificado por ``customer_unique_id``: no Olist, ``customer_id``
    muda a cada pedido.

    Parameters
    ----------
    snapshot_dir : Path
        Snapshot dos dados brutos.

    Returns
    -------
    pl.DataFrame
        Interações validadas, ordenadas por data.

    Raises
    ------
    pandera.errors.SchemaError
        Se o contrato for violado.

    Examples
    --------
    >>> build_interactions(Path("data/bronze/olist/..."))  # doctest: +SKIP
    """
    orders = _read_csv(snapshot_dir, "orders").filter(
        ~pl.col("order_status").is_in(list(INVALID_STATUS))
    )
    customers = _read_csv(snapshot_dir, "customers").select(
        "customer_id", "customer_unique_id", "customer_state"
    )
    products = _read_csv(snapshot_dir, "products").select("product_id", "product_category_name")
    items = (
        _read_csv(snapshot_dir, "order_items")
        .group_by("order_id", "product_id")
        .agg(pl.col("price").cast(pl.Float64).mean(), pl.len().cast(pl.Int64).alias("quantity"))
    )
    interactions = (
        items.join(orders.select("order_id", "customer_id", "order_purchase_timestamp"), "order_id")
        .join(customers, "customer_id")
        .join(products, "product_id", how="left")
        .select(
            pl.col("customer_unique_id").alias("customer_id"),
            "order_id",
            "product_id",
            pl.col("product_category_name").fill_null(UNKNOWN_CATEGORY).alias("category"),
            pl.col("customer_state").alias("state"),
            _parse_datetime("order_purchase_timestamp").alias("timestamp"),
            "price",
            "quantity",
        )
        .sort("timestamp", "order_id", "product_id")
    )
    return InteractionSchema.validate(interactions)


def build_reviews(snapshot_dir: Path, interactions: pl.DataFrame) -> pl.DataFrame:
    """Atribui avaliações aos produtos de pedidos com um único produto.

    A data de disponibilidade é a da resposta do cliente, posterior à compra; é ela
    que define se a avaliação pode ser usada antes de um corte temporal.

    Parameters
    ----------
    snapshot_dir : Path
        Snapshot dos dados brutos.
    interactions : pl.DataFrame
        Saída de :func:`build_interactions`.

    Returns
    -------
    pl.DataFrame
        Avaliações validadas; ``text`` pode ser vazio.

    Examples
    --------
    >>> build_reviews(Path("data/bronze/olist/..."), interactions)  # doctest: +SKIP
    """
    single_product = (
        interactions.group_by("order_id")
        .agg(pl.col("product_id").first(), pl.len().alias("n_products"))
        .filter(pl.col("n_products") == 1)
        .drop("n_products")
    )
    reviews = (
        _read_csv(snapshot_dir, "order_reviews")
        .join(single_product, "order_id")
        .select(
            "product_id",
            _parse_datetime("review_answer_timestamp").alias("available_at"),
            pl.col("review_score").cast(pl.Int64).alias("score"),
            pl.concat_str(
                [
                    pl.col("review_comment_title").fill_null(""),
                    pl.col("review_comment_message").fill_null(""),
                ],
                separator=" ",
            )
            .str.strip_chars()
            .alias("text"),
        )
        .sort("available_at", "product_id", "text")
    )
    return ReviewSchema.validate(reviews)


def run_preparation(snapshot_dir: Path, silver_dir: Path) -> None:
    """Grava ``interactions.parquet`` e ``reviews.parquet``.

    Parameters
    ----------
    snapshot_dir : Path
        Snapshot dos dados brutos.
    silver_dir : Path
        Destino das tabelas da camada silver.

    Examples
    --------
    >>> run_preparation(snapshot, Path("data/silver"))  # doctest: +SKIP
    """
    silver_dir.mkdir(parents=True, exist_ok=True)
    interactions = build_interactions(snapshot_dir)
    reviews = build_reviews(snapshot_dir, interactions)
    interactions.write_parquet(silver_dir / "interactions.parquet")
    reviews.write_parquet(silver_dir / "reviews.parquet")
    logger.info(f"Preparados {interactions.height:,} interações e {reviews.height:,} avaliações")


def load_silver(silver_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Carrega as tabelas da camada silver.

    Parameters
    ----------
    silver_dir : Path
        Diretório com os parquet.

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame]
        Interações e avaliações.

    Raises
    ------
    FileNotFoundError
        Se a preparação ainda não foi executada.

    Examples
    --------
    >>> interactions, reviews = load_silver(Path("data/silver"))  # doctest: +SKIP
    """
    return (
        pl.read_parquet(silver_dir / "interactions.parquet"),
        pl.read_parquet(silver_dir / "reviews.parquet"),
    )
