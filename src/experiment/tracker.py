"""Registro de execuções no MLflow com backend SQLite."""

from pathlib import Path
from typing import Any

from config.settings import ExperimentConfig


def save_run(
    config: ExperimentConfig,
    name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
) -> None:
    """Grava parâmetros, métricas e rastreabilidade de um modelo.

    Parameters
    ----------
    config : ExperimentConfig
        URI e nome do experimento; se desabilitado, não faz nada.
    name : str
        Nome da execução (modelo).
    params : dict[str, Any]
        Hiperparâmetros e protocolo.
    metrics : dict[str, float]
        Métricas; os nomes não podem conter ``@``.
    tags : dict[str, str]
        SHA do Git e hash dos dados.

    Examples
    --------
    >>> save_run(settings.experiment, "popularity", {}, {"ndcg_at_10": 0.1}, {})  # doctest: +SKIP
    """
    if not config.enabled:
        return
    import mlflow  # noqa: PLC0415 - importação lenta, só quando necessária

    if config.tracking_uri.startswith("sqlite:///"):
        Path(config.tracking_uri.removeprefix("sqlite:///")).parent.mkdir(
            parents=True, exist_ok=True
        )
    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.name)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
