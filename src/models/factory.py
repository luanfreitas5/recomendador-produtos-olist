"""Criação dos modelos a partir do nome e da grade de parâmetros."""

from itertools import product

from config.settings import Settings
from models.base import Recommender
from models.baselines import PopularityRecommender, RandomRecommender, TopCategoryRecommender
from models.embedding import EmbeddingRecommender
from models.hybrid import HybridRanker
from models.item_knn import ItemKNNRecommender


def expand_grid(grid: dict[str, list[int | float]]) -> list[dict[str, int | float]]:
    """Expande uma grade de parâmetros em todas as combinações.

    Parameters
    ----------
    grid : dict[str, list[int | float]]
        Parâmetro para lista de valores.

    Returns
    -------
    list[dict[str, int | float]]
        Uma configuração por combinação (ao menos uma, vazia).

    Examples
    --------
    >>> expand_grid({"a": [1, 2]})
    [{'a': 1}, {'a': 2}]
    """
    return [dict(zip(grid, values, strict=True)) for values in product(*grid.values())]


def create_model(name: str, params: dict[str, int | float], settings: Settings) -> Recommender:
    """Instancia um recomendador.

    Parameters
    ----------
    name : str
        Nome usado em ``model_params.yaml``.
    params : dict[str, int | float]
        Hiperparâmetros.
    settings : Settings
        Configuração do projeto.

    Returns
    -------
    Recommender
        Modelo ainda não ajustado.

    Raises
    ------
    ValueError
        Se o nome for desconhecido.

    Examples
    --------
    >>> create_model("popularity_recent", {"window_days": 30}, settings)  # doctest: +SKIP
    """
    if name == "random":
        return RandomRecommender(seed=settings.seed)
    if name == "hybrid":
        return HybridRanker(settings.ranker, seed=settings.seed, **params)  # pyright: ignore[reportArgumentType]
    classes: dict[str, type[Recommender]] = {
        "popularity": PopularityRecommender,
        "popularity_recent": PopularityRecommender,
        "top_category": TopCategoryRecommender,
        "item_knn": ItemKNNRecommender,
        "embedding": EmbeddingRecommender,
    }
    if name not in classes:
        raise ValueError(f"Modelo desconhecido: {name}")
    return classes[name](**params)
