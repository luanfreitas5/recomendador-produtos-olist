"""Ingestão, limpeza e divisão temporal dos dados.

Módulos
-------
downloader : snapshot idempotente do Kaggle em ``data/bronze`` (``download_dataset``).
loader : ``data/bronze`` para ``data/silver`` (``run_preparation``, ``load_silver``).
splitter : casos de avaliação após o corte temporal (``build_eval_cases``).
"""
