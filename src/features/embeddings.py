"""Embeddings de avaliações em português e índice de similaridade.

O encoder é pré-treinado e não é ajustado nos dados; por isso os textos podem ser
codificados de uma só vez. O filtro temporal acontece na agregação por item.
"""

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from features.history import TrainData

logger = logging.getLogger(__name__)


class TextEncoder(Protocol):
    """Interface mínima de um codificador de textos."""

    def encode(self, sentences: Sequence[str], **kwargs: object) -> np.ndarray:
        """Retorna um vetor por sentença."""
        ...


def load_encoder(model_name: str) -> TextEncoder:
    """Carrega o modelo do sentence-transformers (importação tardia).

    Parameters
    ----------
    model_name : str
        Nome do modelo no Hugging Face Hub.

    Returns
    -------
    TextEncoder
        Modelo pronto para codificar.

    Examples
    --------
    >>> name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    >>> load_encoder(name)  # doctest: +SKIP
    """
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    return SentenceTransformer(model_name)  # pyright: ignore[reportReturnType]


def compute_review_vectors(
    texts: Sequence[str],
    model_name: str,
    cache_dir: Path,
    batch_size: int = 64,
    encoder: TextEncoder | None = None,
) -> np.ndarray:
    """Codifica os textos, com cache em disco indexado pelo conteúdo.

    Parameters
    ----------
    texts : Sequence[str]
        Textos das avaliações; vazios viram vetores nulos.
    model_name : str
        Modelo usado (entra na chave do cache).
    cache_dir : Path
        Diretório do cache.
    batch_size : int, optional
        Tamanho do lote, by default 64.
    encoder : TextEncoder | None, optional
        Codificador já carregado, by default None.

    Returns
    -------
    np.ndarray
        Matriz (n_textos, dimensão) normalizada.

    Raises
    ------
    ValueError
        Se não houver nenhum texto preenchido.

    Examples
    --------
    >>> compute_review_vectors(["ótimo produto"], "modelo", Path("cache"))  # doctest: +SKIP
    """
    filled = [position for position, text in enumerate(texts) if text]
    if not filled:
        raise ValueError("Nenhuma avaliação com texto para codificar")
    key = hashlib.sha256("\x1e".join([model_name, *texts]).encode()).hexdigest()[:16]
    cache_path = cache_dir / f"review_vectors_{key}.npy"
    if cache_path.exists():
        logger.info(f"Embeddings lidos do cache: {cache_path.name}")
        return np.load(cache_path)

    encoder = encoder or load_encoder(model_name)
    encoded = encoder.encode(
        [texts[position] for position in filled],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    vectors = np.zeros((len(texts), encoded.shape[1]), dtype=np.float32)
    vectors[filled] = encoded
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vectors)
    return vectors


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normaliza as linhas em L2, preservando linhas nulas.

    Parameters
    ----------
    matrix : np.ndarray
        Matriz (n, d).

    Returns
    -------
    np.ndarray
        Matriz normalizada em float32.

    Examples
    --------
    >>> normalize_rows(np.array([[3.0, 4.0]])).round(1).tolist()
    [[0.6000000238418579, 0.800000011920929]]
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def build_item_matrix(data: TrainData) -> np.ndarray:
    """Agrega os embeddings por item, com recuo para o centróide da categoria.

    Itens sem avaliação textual (inclusive produtos novos) recebem o centróide da
    categoria; categorias sem texto recebem o centróide global.

    Parameters
    ----------
    data : TrainData
        Janela de treino.

    Returns
    -------
    np.ndarray
        Matriz (n_itens, dimensão) normalizada.

    Examples
    --------
    >>> matrix = build_item_matrix(data)  # doctest: +SKIP
    """
    vectors = data.review_vectors
    dimension = vectors.shape[1]
    has_text = np.any(vectors != 0, axis=1) if len(vectors) else np.zeros(0, dtype=bool)
    positions = np.array(
        [data.item_index[p] for p in data.reviews["product_id"].to_list()], dtype=int
    )[has_text]

    totals = np.zeros((data.n_items, dimension), dtype=np.float64)
    np.add.at(totals, positions, vectors[has_text])
    items = normalize_rows(totals)
    covered = np.bincount(positions, minlength=data.n_items) > 0

    centroids = np.zeros((data.n_categories, dimension), dtype=np.float64)
    np.add.at(centroids, data.item_category[covered], items[covered])
    global_centroid = items[covered].sum(axis=0) if covered.any() else np.zeros(dimension)
    centroids[~np.any(centroids != 0, axis=1)] = global_centroid
    items[~covered] = normalize_rows(centroids)[data.item_category[~covered]]
    return items


def build_index(item_matrix: np.ndarray) -> faiss.Index:
    """Cria um índice exato de produto interno (cosseno, pois as linhas são unitárias).

    Parameters
    ----------
    item_matrix : np.ndarray
        Matriz (n_itens, dimensão) em float32.

    Returns
    -------
    faiss.Index
        Índice pronto para busca.

    Examples
    --------
    >>> index = build_index(item_matrix)  # doctest: +SKIP
    """
    index = faiss.IndexFlatIP(item_matrix.shape[1])
    index.add(np.ascontiguousarray(item_matrix, dtype=np.float32))
    return index
