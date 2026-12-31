"""Ponto de entrada: ``download``, ``prepare``, ``diagnose``, ``train`` ou ``all``."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from analysis.diagnostics import run_diagnostics
from config.log_setup import configure_logging
from config.settings import ROOT, Settings, load_settings
from data.downloader import download_dataset, find_latest_snapshot
from data.loader import load_silver, run_preparation

logger = logging.getLogger(__name__)

STEPS = ("download", "prepare", "diagnose", "train")


def run_step(step: str, settings: Settings, force: bool = False) -> None:
    """Executa uma etapa do pipeline.

    Parameters
    ----------
    step : str
        Uma de ``STEPS``.
    settings : Settings
        Configuração validada.
    force : bool, optional
        Força um novo download, by default False.

    Raises
    ------
    FileNotFoundError
        Se a etapa anterior não tiver sido executada.
    ValueError
        Se a etapa for desconhecida.

    Examples
    --------
    >>> run_step("diagnose", load_settings())  # doctest: +SKIP
    """
    paths = settings.paths
    if step == "download":
        download = settings.download
        download_dataset(
            download.dataset, paths.bronze, download.license_id, download.terms_url, force=force
        )
    elif step == "prepare":
        snapshot = find_latest_snapshot(paths.bronze / "olist")
        if snapshot is None:
            raise FileNotFoundError("Sem dados brutos; execute a etapa 'download'")
        run_preparation(snapshot, paths.silver)
    elif step == "diagnose":
        interactions, _ = load_silver(paths.silver)
        run_diagnostics(interactions, paths.docs)
    elif step == "train":
        # importação tardia: torch, faiss e lightgbm só quando necessários
        from pipelines.experiment import run_experiment  # noqa: PLC0415

        run_experiment(settings)
    else:
        raise ValueError(f"Etapa desconhecida: {step}")


def main(argv: Sequence[str] | None = None) -> int:
    """Interpreta a linha de comando e executa as etapas.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos, by default os do processo.

    Returns
    -------
    int
        Código de saída.

    Examples
    --------
    >>> main(["diagnose"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description="Recomendador híbrido Olist")
    parser.add_argument("step", choices=[*STEPS, "all"])
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs")
    parser.add_argument("--force", action="store_true", help="novo snapshot no download")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args(argv)

    configure_logging(args.log_level)
    try:
        settings = load_settings(args.config_dir)
        for step in STEPS if args.step == "all" else (args.step,):
            logger.info(f"Etapa: {step}")
            run_step(step, settings, args.force)
    except (FileNotFoundError, ValueError, httpx.HTTPError):
        logger.exception("Falha no pipeline")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
