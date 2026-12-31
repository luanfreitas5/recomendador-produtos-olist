"""Seleção de parâmetros na validação e avaliação final no teste."""

import logging
from datetime import date, datetime, time
from typing import Any

import numpy as np
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from config.log_setup import CONSOLE
from config.reproducibility import compute_sha256, configure_seeds, read_git_sha
from config.settings import Settings
from data.loader import load_silver
from data.splitter import build_eval_cases
from evaluation.cold_start import evaluate_item_cold_start
from evaluation.evaluator import EvaluationResult, evaluate_model
from evaluation.reports import BASELINE, write_reports
from experiment.tracker import save_run
from features.embeddings import TextEncoder, compute_review_vectors
from features.history import TrainData, build_train_data
from metrics.confidence import compare_paired
from models.factory import create_model, expand_grid
from models.hybrid import HybridRanker

logger = logging.getLogger(__name__)


def _to_datetime(day: date) -> datetime:
    """Meia-noite do dia informado."""
    return datetime.combine(day, time.min)


def select_params(
    name: str, data: TrainData, cases: list, settings: Settings
) -> dict[str, int | float]:
    """Escolhe a melhor combinação da grade pelo NDCG de produto na validação.

    Parameters
    ----------
    name : str
        Modelo.
    data : TrainData
        Treino anterior ao corte de validação.
    cases : list
        Casos de validação.
    settings : Settings
        Configuração.

    Returns
    -------
    dict[str, int | float]
        Parâmetros escolhidos.

    Examples
    --------
    >>> select_params("popularity_recent", data, cases, settings)  # doctest: +SKIP
    """
    grid = expand_grid(settings.models[name])
    if len(grid) == 1:
        return grid[0]
    metric = f"product_ndcg_at_{settings.evaluation.primary_k}"
    config = settings.evaluation.model_copy(update={"n_bootstrap": 1})
    scores = []
    for params in grid:
        model = create_model(name, params, settings).fit(data)
        scores.append(evaluate_model(model, cases, config).per_user[metric].mean())
        logger.info(f"Validação {name} {params}: {metric}={scores[-1]:.5f}")
    return grid[int(np.argmax(scores))]


def run_experiment(settings: Settings, encoder: TextEncoder | None = None) -> dict[str, Any]:
    """Executa o experimento completo e grava os relatórios.

    Parameters
    ----------
    settings : Settings
        Configuração validada.
    encoder : TextEncoder | None, optional
        Codificador alternativo (testes), by default None.

    Returns
    -------
    dict[str, Any]
        Conteúdo de ``reports/metrics/resultados.json``.

    Raises
    ------
    FileNotFoundError
        Se os dados da camada silver não existirem.
    ValueError
        Se ``popularity_recent`` não estiver entre os modelos.

    Examples
    --------
    >>> results = run_experiment(load_settings())  # doctest: +SKIP
    """
    if BASELINE not in settings.models:
        raise ValueError(f"O baseline {BASELINE} é obrigatório em model_params.yaml")
    configure_seeds(settings.seed)
    interactions, reviews = load_silver(settings.paths.silver)
    vectors = compute_review_vectors(
        reviews["text"].to_list(),
        settings.embeddings.model_name,
        settings.paths.gold,
        settings.embeddings.batch_size,
        encoder,
    )
    split, evaluation = settings.split, settings.evaluation
    val_cutoff = _to_datetime(split.val_cutoff)
    test_cutoff = _to_datetime(split.test_cutoff)
    test_end = _to_datetime(split.test_end)

    val_data = build_train_data(interactions, reviews, vectors, val_cutoff)
    val_cases = build_eval_cases(interactions, val_data, test_cutoff, evaluation.exclude_seen)
    test_data = build_train_data(interactions, reviews, vectors, test_cutoff)
    test_cases = build_eval_cases(interactions, test_data, test_end, evaluation.exclude_seen)

    total_items = sum(case.n_relevant_items for case in test_cases)
    warm_items = sum(len(case.relevant_items) for case in test_cases)
    protocol = {
        "test_cutoff": split.test_cutoff.isoformat(),
        "test_end": split.test_end.isoformat(),
        "n_cases": len(test_cases),
        "warm_share": float(np.mean([case.is_warm for case in test_cases])),
        "cold_item_share": 1 - warm_items / total_items,
        "n_items": test_data.n_items,
        "n_categories": test_data.n_categories,
    }
    tags = {
        "git_sha": read_git_sha(),
        "data_sha256": compute_sha256(settings.paths.silver / "interactions.parquet"),
    }

    evaluations: dict[str, EvaluationResult] = {}
    best_params: dict[str, dict[str, int | float]] = {}
    importance: dict[str, int] = {}
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=CONSOLE,
    )
    with progress:
        for name in progress.track(list(settings.models), description="Modelos"):
            best_params[name] = select_params(name, val_data, val_cases, settings)
            model = create_model(name, best_params[name], settings).fit(test_data)
            evaluations[name] = evaluate_model(model, test_cases, evaluation, settings.seed)
            if isinstance(model, HybridRanker):
                importance = model.compute_importance()

    metric = f"product_ndcg_at_{evaluation.primary_k}"
    models: dict[str, Any] = {}
    for name, result in evaluations.items():
        mean, low, high = compare_paired(
            result.per_user[metric],
            evaluations[BASELINE].per_user[metric],
            evaluation.n_bootstrap,
            evaluation.confidence_level,
            settings.seed,
        )
        models[name] = {
            "params": best_params[name],
            "summary": result.summary,
            "beyond": result.beyond,
            "delta": {"mean": mean, "low": low, "high": high},
        }
        save_run(
            settings.experiment,
            name,
            {**best_params[name], **protocol, "seed": settings.seed},
            {
                **{key.replace("/", "."): v["mean"] for key, v in result.summary.items()},
                **result.beyond,
            },
            tags,
        )

    results = {
        "protocol": protocol,
        "tags": tags,
        "models": models,
        "item_cold_start": evaluate_item_cold_start(
            interactions,
            reviews,
            vectors,
            test_cutoff,
            test_end,
            settings=settings,
            best_params=best_params,
        ),
        "feature_importance": importance,
    }
    write_reports(results, settings.paths.reports, evaluation.primary_k)
    logger.info(f"Relatórios gravados em {settings.paths.reports}")
    return results
