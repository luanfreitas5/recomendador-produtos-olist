"""Modelos de recomendação.

Módulos
-------
base : ``Recommender``, ``Query`` e seleção de top-k.
baselines : aleatório, popularidade, popularidade recente e categoria mais comprada.
item_knn : vizinhança item-item por coocorrência.
embedding : similaridade de embeddings de avaliações (FAISS).
hybrid : ranqueador LightGBM.
factory : ``create_model``.
"""
