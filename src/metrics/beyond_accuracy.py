"""Métricas além da acurácia: cobertura, diversidade, novidade e viés de popularidade."""

import numpy as np


def calculate_coverage(top: np.ndarray, n_items: int) -> float:
    """Fração do catálogo presente em ao menos uma lista.

    Parameters
    ----------
    top : np.ndarray
        Matriz (n_usuarios, k) de índices.
    n_items : int
        Tamanho do catálogo.

    Returns
    -------
    float
        Cobertura entre 0 e 1.

    Examples
    --------
    >>> calculate_coverage(np.array([[0, 1], [1, 2]]), 6)
    0.5
    """
    return len(np.unique(top)) / n_items


def calculate_diversity(top: np.ndarray, item_category: np.ndarray) -> float:
    """Fração média de pares da lista com categorias diferentes.

    Parameters
    ----------
    top : np.ndarray
        Matriz (n_usuarios, k) de índices.
    item_category : np.ndarray
        Categoria de cada item.

    Returns
    -------
    float
        0 quando todos são da mesma categoria, 1 quando todas diferem.

    Examples
    --------
    >>> calculate_diversity(np.array([[0, 1]]), np.array([0, 1]))
    1.0
    """
    k = top.shape[1]
    if k < 2:
        return 0.0
    categories = item_category[top]
    different = categories[:, :, None] != categories[:, None, :]
    return float(different.sum(axis=(1, 2)).mean() / (k * (k - 1)))


def calculate_novelty(top: np.ndarray, train_counts: np.ndarray) -> float:
    """Autoinformação média, ``-log2 p(item)``, com suavização de Laplace.

    Parameters
    ----------
    top : np.ndarray
        Matriz (n_usuarios, k) de índices.
    train_counts : np.ndarray
        Vendas por item no treino.

    Returns
    -------
    float
        Maior valor indica recomendações menos óbvias.

    Examples
    --------
    >>> round(calculate_novelty(np.array([[0]]), np.array([1.0, 1.0])), 3)
    1.0
    """
    probability = (train_counts + 1) / (train_counts + 1).sum()
    return float(-np.log2(probability[top]).mean())


def calculate_popularity_bias(top: np.ndarray, train_counts: np.ndarray) -> dict[str, float]:
    """Mede a concentração da exposição nos itens populares.

    Parameters
    ----------
    top : np.ndarray
        Matriz (n_usuarios, k) de índices.
    train_counts : np.ndarray
        Vendas por item no treino.

    Returns
    -------
    dict[str, float]
        ``popularity_percentile`` médio, ``head_share`` (fatia do 1% mais vendido) e
        ``gini`` da exposição ponderada pela posição.

    Examples
    --------
    >>> calculate_popularity_bias(np.array([[0]]), np.array([9.0, 1.0]))["head_share"]
    1.0
    """
    n_items = len(train_counts)
    ranks = np.empty(n_items)
    ranks[np.argsort(train_counts, kind="stable")] = np.arange(1, n_items + 1)
    head = np.argsort(-train_counts, kind="stable")[: max(1, n_items // 100)]
    weights = np.tile(1.0 / np.log2(np.arange(2, top.shape[1] + 2)), (len(top), 1))
    exposure = np.bincount(top.ravel(), weights=weights.ravel(), minlength=n_items)
    cumulative = np.cumsum(np.sort(exposure))
    gini = 1 - 2 * cumulative.sum() / (cumulative[-1] * n_items) + 1 / n_items
    return {
        "popularity_percentile": float((ranks[top] / n_items).mean()),
        "head_share": float(exposure[head].sum() / exposure.sum()),
        "gini": float(gini),
    }
