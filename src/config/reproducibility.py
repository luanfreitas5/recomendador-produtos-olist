"""Sementes, hashes de arquivos e versão do código."""

import hashlib
import os
import random
import subprocess  # nosec B404
from pathlib import Path

import numpy as np


def configure_seeds(seed: int) -> None:
    """Fixa as fontes globais de aleatoriedade.

    Parameters
    ----------
    seed : int
        Semente do experimento.

    Examples
    --------
    >>> configure_seeds(42)
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - bibliotecas externas usam o gerador global


def compute_sha256(path: Path) -> str:
    """Calcula o SHA-256 de um arquivo em blocos.

    Parameters
    ----------
    path : Path
        Arquivo a ser resumido.

    Returns
    -------
    str
        Hash hexadecimal.

    Examples
    --------
    >>> compute_sha256(Path("pyproject.toml"))  # doctest: +SKIP
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def read_git_sha() -> str:
    """Retorna o SHA do commit atual ou ``"sem-git"``.

    Returns
    -------
    str
        SHA do ``HEAD``.

    Examples
    --------
    >>> read_git_sha()  # doctest: +SKIP
    """
    try:
        result = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "sem-git"
    return result.stdout.strip()
