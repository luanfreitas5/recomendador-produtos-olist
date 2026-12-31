"""Dados sintéticos no formato do Olist; nenhum dado real é usado nos testes."""

import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from config.settings import ROOT, Settings, load_settings
from data.loader import load_silver, run_preparation
from features.history import TrainData, build_train_data

CUTOFF = datetime(2018, 6, 1)


class FakeEncoder:
    """Vetores determinísticos a partir do texto, sem baixar modelo."""

    def encode(self, sentences, **kwargs):
        """Um vetor unitário de 8 dimensões por sentença."""
        rows = [np.random.default_rng(sum(s.encode())).random(8) for s in sentences]
        matrix = np.array(rows, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def write_synthetic_olist(target: Path, n_orders: int = 900, seed: int = 42) -> Path:
    """Grava os cinco CSVs com recompra, cauda longa e produtos tardios."""
    rng = np.random.default_rng(seed)
    target.mkdir(parents=True, exist_ok=True)
    products = [f"p{i:02d}" for i in range(30)]
    weights = 1 / np.arange(1, 31)
    weights /= weights.sum()
    orders, customers, items, reviews = [], [], [], []
    for i in range(n_orders):
        when = datetime(2017, 6, 1) + timedelta(days=int(i * 450 / n_orders), hours=i % 20)
        stamp = when.strftime("%Y-%m-%d %H:%M:%S")
        unique = f"u{rng.integers(0, 250)}"
        status = "canceled" if i % 97 == 0 else "delivered"
        orders.append((f"o{i}", f"c{i}", status, stamp))
        customers.append((f"c{i}", unique, ["SP", "RJ", "MG"][i % 3]))
        product = products[rng.choice(30, p=weights)]
        items.append((f"o{i}", "1", product, str(10.0 + int(product[1:]))))
        answered = (when + timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S")
        text = f"produto {product} muito bom" if i % 2 == 0 else None
        reviews.append((f"o{i}", str(1 + i % 5), None, text, answered))

    def save(name: str, columns: list[str], rows: list[tuple]) -> None:
        frame = pl.DataFrame(rows, schema=dict.fromkeys(columns, pl.String), orient="row")
        frame.write_csv(target / f"olist_{name}_dataset.csv")

    save("orders", ["order_id", "customer_id", "order_status", "order_purchase_timestamp"], orders)
    save("customers", ["customer_id", "customer_unique_id", "customer_state"], customers)
    save("order_items", ["order_id", "order_item_id", "product_id", "price"], items)
    save(
        "order_reviews",
        [
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_answer_timestamp",
        ],
        reviews,
    )
    save(
        "products",
        ["product_id", "product_category_name"],
        [(p, None if p == "p29" else f"categoria_{int(p[1:]) % 5}") for p in products],
    )
    return target


@pytest.fixture(scope="session")
def snapshot_dir(tmp_path_factory) -> Path:
    """Snapshot bruto sintético."""
    return write_synthetic_olist(tmp_path_factory.mktemp("bronze"))


@pytest.fixture(scope="session")
def silver(snapshot_dir, tmp_path_factory) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Tabelas da camada silver."""
    target = tmp_path_factory.mktemp("silver")
    run_preparation(snapshot_dir, target)
    return load_silver(target)


@pytest.fixture(scope="session")
def vectors(silver) -> np.ndarray:
    """Embeddings falsos alinhados às avaliações."""
    texts = silver[1]["text"].to_list()
    matrix = np.zeros((len(texts), 8), dtype=np.float32)
    filled = [i for i, t in enumerate(texts) if t]
    matrix[filled] = FakeEncoder().encode([texts[i] for i in filled])
    return matrix


@pytest.fixture(scope="session")
def train_data(silver, vectors) -> TrainData:
    """Janela de treino antes do corte de teste."""
    return build_train_data(silver[0], silver[1], vectors, CUTOFF)


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Configuração real do repositório, reduzida e apontando para um diretório temporário."""
    config_dir = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", config_dir)
    base = load_settings(config_dir, root_dir=tmp_path)
    return base.model_copy(
        update={
            "evaluation": base.evaluation.model_copy(update={"n_bootstrap": 20}),
            "experiment": base.experiment.model_copy(update={"enabled": False}),
            "ranker": base.ranker.model_copy(update={"min_child_samples": 5}),
            "models": {
                "random": {},
                "popularity": {},
                "popularity_recent": {"window_days": [30, 90]},
                "top_category": {},
                "item_knn": {},
                "embedding": {},
                "hybrid": {"n_estimators": [10]},
            },
        }
    )
