"""Diagnóstico de recompra, categorias e esparsidade."""

import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)

LOW_REPEAT_SHARE = 0.10
HIGH_SPARSITY = 0.99


@dataclass(frozen=True)
class Diagnostics:
    """Números do diagnóstico."""

    n_customers: int
    n_orders: int
    n_products: int
    n_categories: int
    repeat_share: float
    product_sparsity: float
    category_sparsity: float
    single_sale_share: float
    orders_per_customer: pl.DataFrame
    categories: pl.DataFrame


def _compute_sparsity(interactions: pl.DataFrame, column: str) -> float:
    """1 menos a densidade da matriz cliente x ``column``."""
    pairs = interactions.select("customer_id", column).n_unique()
    size = interactions["customer_id"].n_unique() * interactions[column].n_unique()
    return 1 - pairs / size


def compute_diagnostics(interactions: pl.DataFrame) -> Diagnostics:
    """Calcula recompra, distribuição por categoria e esparsidade.

    Parameters
    ----------
    interactions : pl.DataFrame
        Tabela silver de interações.

    Returns
    -------
    Diagnostics
        Indicadores calculados.

    Raises
    ------
    ValueError
        Se a tabela estiver vazia.

    Examples
    --------
    >>> diagnostics = compute_diagnostics(interactions)  # doctest: +SKIP
    """
    if interactions.is_empty():
        raise ValueError("Sem interações para diagnosticar")
    per_customer = interactions.group_by("customer_id").agg(
        pl.col("order_id").n_unique().alias("orders")
    )
    per_product = interactions.group_by("product_id").agg(pl.col("quantity").sum())
    categories = (
        interactions.group_by("category")
        .agg(
            pl.col("quantity").sum().alias("units"),
            pl.col("product_id").n_unique().alias("products"),
        )
        .with_columns((pl.col("units") / pl.col("units").sum()).alias("share"))
        .sort("units", "category", descending=[True, False])
    )
    return Diagnostics(
        n_customers=per_customer.height,
        n_orders=interactions["order_id"].n_unique(),
        n_products=per_product.height,
        n_categories=categories.height,
        repeat_share=per_customer.filter(pl.col("orders") > 1).height / per_customer.height,
        product_sparsity=_compute_sparsity(interactions, "product_id"),
        category_sparsity=_compute_sparsity(interactions, "category"),
        single_sale_share=per_product.filter(pl.col("quantity") == 1).height / per_product.height,
        orders_per_customer=per_customer.group_by("orders").len().sort("orders"),
        categories=categories,
    )


def build_conclusions(diagnostics: Diagnostics) -> list[str]:
    """Deriva conclusões condicionadas aos números observados.

    Parameters
    ----------
    diagnostics : Diagnostics
        Indicadores.

    Returns
    -------
    list[str]
        Frases em português.

    Examples
    --------
    >>> build_conclusions(diagnostics)  # doctest: +SKIP
    """
    conclusions = []
    if diagnostics.repeat_share < LOW_REPEAT_SHARE:
        conclusions.append(
            f"Só {diagnostics.repeat_share:.1%} dos clientes compraram mais de uma vez: a maioria "
            "das recomendações é para clientes sem histórico. Popularidade (recente e por UF) é o "
            "baseline a bater e a filtragem colaborativa pura tem pouco sinal."
        )
    else:
        conclusions.append(
            f"{diagnostics.repeat_share:.1%} dos clientes recompraram: há histórico suficiente "
            "para avaliar personalização em um segmento relevante."
        )
    if diagnostics.product_sparsity > HIGH_SPARSITY:
        conclusions.append(
            f"Esparsidade cliente x produto de {diagnostics.product_sparsity:.4%}: fatoração de "
            "matrizes é desaconselhada; atributos de conteúdo e agregação por categoria ajudam."
        )
    conclusions.append(
        f"{diagnostics.single_sale_share:.1%} dos produtos venderam uma única unidade: cauda "
        "longa, sem estatística própria por item."
    )
    top = diagnostics.categories.head(10)["share"].sum()
    conclusions.append(
        f"As 10 maiores categorias concentram {top:.1%} das unidades; por isso a tarefa também é "
        "avaliada no nível de categoria."
    )
    return conclusions


def build_markdown(diagnostics: Diagnostics, top_n: int = 15) -> str:
    """Monta o conteúdo de ``docs/diagnostico.md``.

    Parameters
    ----------
    diagnostics : Diagnostics
        Indicadores.
    top_n : int, optional
        Categorias listadas, by default 15.

    Returns
    -------
    str
        Documento Markdown.

    Examples
    --------
    >>> text = build_markdown(diagnostics)  # doctest: +SKIP
    """
    d = diagnostics
    lines = [
        "# Diagnóstico do dataset Olist",
        "",
        "Gerado por `python src/main.py diagnose`. Pedidos cancelados ou indisponíveis excluídos.",
        "Análise descritiva sobre o período completo; nenhum modelo é ajustado com estes números.",
        "",
        "## Indicadores",
        "",
        "| Indicador | Valor |",
        "|---|---|",
        f"| Clientes únicos | {d.n_customers:,} |",
        f"| Pedidos | {d.n_orders:,} |",
        f"| Produtos | {d.n_products:,} |",
        f"| Categorias | {d.n_categories:,} |",
        f"| Clientes com mais de um pedido | {d.repeat_share:.2%} |",
        f"| Esparsidade cliente x produto | {d.product_sparsity:.4%} |",
        f"| Esparsidade cliente x categoria | {d.category_sparsity:.4%} |",
        f"| Produtos com uma única unidade vendida | {d.single_sale_share:.2%} |",
        "",
        "## Pedidos por cliente",
        "",
        "| Pedidos | Clientes |",
        "|---|---|",
        *[f"| {orders} | {count:,} |" for orders, count in d.orders_per_customer.rows()],
        "",
        f"## Itens por categoria (top {top_n})",
        "",
        "| Categoria | Unidades | Produtos | Participação |",
        "|---|---|---|---|",
        *[
            f"| {name} | {units:,} | {products:,} | {share:.1%} |"
            for name, units, products, share in d.categories.head(top_n).rows()
        ],
        "",
        "## Conclusões",
        "",
        *[f"- {text}" for text in build_conclusions(d)],
        "",
    ]
    return "\n".join(lines)


def run_diagnostics(interactions: pl.DataFrame, docs_dir: Path) -> Diagnostics:
    """Calcula o diagnóstico e grava ``diagnostico.md``.

    Parameters
    ----------
    interactions : pl.DataFrame
        Interações.
    docs_dir : Path
        Diretório de documentação.

    Returns
    -------
    Diagnostics
        Indicadores calculados.

    Examples
    --------
    >>> run_diagnostics(interactions, Path("docs"))  # doctest: +SKIP
    """
    diagnostics = compute_diagnostics(interactions)
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "diagnostico.md").write_text(build_markdown(diagnostics), encoding="utf-8")
    logger.info(f"Diagnóstico gravado (recompra={diagnostics.repeat_share:.2%})")
    return diagnostics
