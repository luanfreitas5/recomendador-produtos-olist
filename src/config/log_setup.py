"""Configuração única de logging: console Rich e arquivo com rotação diária."""

import logging
import logging.config
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.logging import RichHandler

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = Console(stderr=True)  # compartilhado com rich.progress


def create_console_handler() -> RichHandler:
    """Cria o handler de console ligado ao console compartilhado.

    Returns
    -------
    RichHandler
        Handler de console.

    Examples
    --------
    >>> handler = create_console_handler()
    """
    return RichHandler(console=CONSOLE, rich_tracebacks=True, show_path=True, markup=False)


def rename_rotated_log(default_name: str) -> str:
    """Converte ``log.log.2026-09-27`` em ``log_2026-09-27.log``.

    Parameters
    ----------
    default_name : str
        Nome gerado pelo ``TimedRotatingFileHandler``.

    Returns
    -------
    str
        Nome no padrão do projeto.

    Examples
    --------
    >>> Path(rename_rotated_log("logs/log.log.2026-09-27")).name
    'log_2026-09-27.log'
    """
    path = Path(default_name)
    stem, date_str = path.name.split(".log.")
    return str(path.with_name(f"{stem}_{date_str}.log"))


def create_daily_file_handler(filename: str, backup_count: int = 30) -> TimedRotatingFileHandler:
    """Cria o handler de arquivo com rotação à meia-noite.

    Parameters
    ----------
    filename : str
        Caminho do arquivo ativo, relativo à raiz do projeto.
    backup_count : int, optional
        Quantidade de arquivos diários mantidos, by default 30.

    Returns
    -------
    TimedRotatingFileHandler
        Handler configurado.

    Examples
    --------
    >>> handler = create_daily_file_handler("logs/log.log")
    """
    path = ROOT / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = TimedRotatingFileHandler(
        path, when="midnight", backupCount=backup_count, encoding="utf-8"
    )
    handler.namer = rename_rotated_log
    return handler


def configure_logging(
    level: str | None = None, config_path: Path = ROOT / "configs" / "logging.yaml"
) -> None:
    """Aplica a configuração de logging. Chamar apenas no ponto de entrada.

    Parameters
    ----------
    level : str | None, optional
        Sobrescreve o nível do root, by default None.
    config_path : Path, optional
        YAML no formato ``dictConfig``.

    Raises
    ------
    FileNotFoundError
        Se o YAML não existir.

    Examples
    --------
    >>> configure_logging("DEBUG")
    """
    config: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if level is not None:
        config["root"]["level"] = level.upper()
    logging.config.dictConfig(config)
    logging.captureWarnings(True)
