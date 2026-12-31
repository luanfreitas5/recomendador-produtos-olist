"""Incerteza das métricas por bootstrap sobre usuários."""

import numpy as np


def _bootstrap_means(values: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Médias de reamostragens com reposição; a semente fixa permite o pareamento."""
    rng = np.random.default_rng(seed)
    return np.array(
        [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)]
    )


def calculate_interval(
    values: np.ndarray, n_boot: int = 1000, level: float = 0.95, seed: int = 42
) -> tuple[float, float, float]:
    """Média e intervalo de confiança por bootstrap.

    Parameters
    ----------
    values : np.ndarray
        Um valor por usuário.
    n_boot : int, optional
        Reamostragens, by default 1000.
    level : float, optional
        Nível de confiança, by default 0.95.
    seed : int, optional
        Semente, by default 42.

    Returns
    -------
    tuple[float, float, float]
        Média, limite inferior e limite superior.

    Raises
    ------
    ValueError
        Se ``values`` for vazio.

    Examples
    --------
    >>> calculate_interval(np.ones(5), n_boot=10)
    (1.0, 1.0, 1.0)
    """
    if len(values) == 0:
        raise ValueError("Sem valores para o bootstrap")
    alpha = (1 - level) / 2 * 100
    low, high = np.percentile(_bootstrap_means(values, n_boot, seed), [alpha, 100 - alpha])
    return float(values.mean()), float(low), float(high)


def compare_paired(
    model: np.ndarray, baseline: np.ndarray, n_boot: int = 1000, level: float = 0.95, seed: int = 42
) -> tuple[float, float, float]:
    """Diferença pareada (modelo menos baseline) nos mesmos usuários.

    Parameters
    ----------
    model : np.ndarray
        Métrica por usuário do modelo.
    baseline : np.ndarray
        Métrica por usuário do baseline, na mesma ordem.
    n_boot : int, optional
        Reamostragens, by default 1000.
    level : float, optional
        Nível de confiança, by default 0.95.
    seed : int, optional
        Semente, by default 42.

    Returns
    -------
    tuple[float, float, float]
        Diferença média e intervalo; só há diferença se o intervalo excluir zero.

    Raises
    ------
    ValueError
        Se os vetores tiverem tamanhos diferentes.

    Examples
    --------
    >>> compare_paired(np.ones(3), np.zeros(3), n_boot=10)
    (1.0, 1.0, 1.0)
    """
    if model.shape != baseline.shape:
        raise ValueError("Comparação pareada exige os mesmos usuários")
    return calculate_interval(model - baseline, n_boot, level, seed)
