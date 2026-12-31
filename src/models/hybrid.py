"""Ranqueador híbrido LightGBM (lambdarank) treinado em uma janela anterior ao corte."""

import logging
from collections.abc import Sequence
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import polars as pl

from config.settings import RankerConfig
from features.embeddings import build_item_matrix
from features.history import TrainData, build_train_data
from features.ranking_features import FEATURE_NAMES, FeatureBuilder
from models.base import Query, Recommender, scale_to_unit
from models.item_knn import ItemKNNRecommender

logger = logging.getLogger(__name__)

NOT_CANDIDATE = -1e9


class HybridRanker(Recommender):
    """Combina popularidade, categoria, coocorrência e embeddings.

    Treino sem vazamento: os atributos vêm de antes de ``cutoff - label_window_days``
    e os rótulos, do primeiro pedido de cada cliente dentro dessa janela. Para a
    inferência, os atributos são recalculados com todo o treino.
    """

    def __init__(
        self, config: RankerConfig, seed: int = 42, num_leaves: int = 31, n_estimators: int = 200
    ) -> None:
        self.config = config
        self.seed = seed
        self.num_leaves = num_leaves
        self.n_estimators = n_estimators

    def _build_features(self, data: TrainData) -> FeatureBuilder:
        """Monta o gerador de atributos de uma janela."""
        knn = ItemKNNRecommender(window_days=self.config.window_days).fit(data)
        return FeatureBuilder(
            data=data,
            item_matrix=build_item_matrix(data),
            similarity=knn.similarity,
            window_days=self.config.window_days,
            n_candidates=self.config.candidates_per_source,
        )

    def _build_training_set(self, data: TrainData) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Gera atributos, rótulos e tamanhos de grupo da janela de rótulos."""
        label_start = data.cutoff - timedelta(days=self.config.label_window_days)
        history = build_train_data(
            data.interactions, data.reviews, data.review_vectors, label_start
        )
        builder = self._build_features(history)
        orders = (
            data.interactions.filter(pl.col("timestamp") >= label_start)
            .sort("timestamp", "order_id")
            .group_by("customer_id", maintain_order=True)
            .agg(
                pl.col("state").first(),
                pl.col("product_id").filter(pl.col("order_id") == pl.col("order_id").first()),
            )
        )
        if orders.height > self.config.max_train_queries:
            orders = orders.sample(self.config.max_train_queries, seed=self.seed)

        blocks, labels, groups = [], [], []
        for customer_id, state, products in orders.select(
            "customer_id", "state", "product_id"
        ).iter_rows():
            relevant = [history.item_index[p] for p in products if p in history.item_index]
            if not relevant:
                continue  # produto novo: não há candidato positivo para aprender
            items, matrix = builder.build_candidates(customer_id, state)
            label = np.isin(items, relevant).astype(int)
            if label.any():
                blocks.append(matrix)
                labels.append(label)
                groups.append(len(items))
        if not groups:
            raise ValueError("Janela de rótulos sem exemplos positivos para o ranqueador")
        logger.info(f"Ranqueador: {len(groups):,} de {orders.height:,} consultas com positivo")
        return np.vstack(blocks), np.concatenate(labels), groups

    def fit(self, data: TrainData) -> "HybridRanker":
        """Treina o LightGBM e prepara os atributos de inferência."""
        features, labels, groups = self._build_training_set(data)
        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            num_leaves=self.num_leaves,
            n_estimators=self.n_estimators,
            learning_rate=self.config.learning_rate,
            min_child_samples=self.config.min_child_samples,
            random_state=self.seed,
            deterministic=True,
            force_row_wise=True,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(features, labels, group=groups, feature_name=list(FEATURE_NAMES))
        self.data = data
        self.builder = self._build_features(data)
        self.fallback = scale_to_unit(self.builder.pop_recent)
        return self

    def compute_importance(self) -> dict[str, int]:
        """Número de divisões por atributo, para o relatório."""
        return dict(zip(FEATURE_NAMES, self.model.feature_importances_.tolist(), strict=True))

    def predict_scores(self, queries: Sequence[Query]) -> np.ndarray:
        """Pontua os candidatos; o restante do catálogo fica abaixo, por popularidade."""
        candidates = [
            self.builder.build_candidates(query.customer_id, query.state) for query in queries
        ]
        features = np.vstack([matrix for _, matrix in candidates])
        predictions = np.asarray(self.model.booster_.predict(features))
        scores = np.tile(NOT_CANDIDATE + self.fallback, (len(queries), 1))
        start = 0
        for row, (items, _) in enumerate(candidates):
            scores[row, items] = predictions[start : start + len(items)]
            start += len(items)
        return scores
