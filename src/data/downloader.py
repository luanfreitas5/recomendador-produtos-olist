"""Download do dataset Olist pela API do Kaggle, com cache local e manifesto."""

import json
import logging
import os
import random
import time
import zipfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import httpx

from config.reproducibility import compute_sha256

logger = logging.getLogger(__name__)

API_URL = "https://www.kaggle.com/api/v1/datasets/download/{dataset}"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
EXPECTED_FILES = (
    "olist_customers_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
)


def build_auth(env: Mapping[str, str]) -> tuple[dict[str, str], tuple[str, str] | None]:
    """Monta a autenticação do Kaggle a partir das variáveis de ambiente.

    Parameters
    ----------
    env : Mapping[str, str]
        Variáveis de ambiente.

    Returns
    -------
    tuple[dict[str, str], tuple[str, str] | None]
        Cabeçalhos e, se for o caso, o par usuário/chave para autenticação básica.

    Raises
    ------
    ValueError
        Se nenhuma credencial estiver definida.

    Examples
    --------
    >>> build_auth({"KAGGLE_API_TOKEN": "abc"})[1] is None
    True
    """
    if token := env.get("KAGGLE_API_TOKEN"):
        return {"Authorization": f"Bearer {token}"}, None
    username, key = env.get("KAGGLE_USERNAME"), env.get("KAGGLE_KEY")
    if username and key:
        return {}, (username, key)
    raise ValueError("Defina KAGGLE_API_TOKEN ou KAGGLE_USERNAME e KAGGLE_KEY (veja .env.example)")


def find_latest_snapshot(source_dir: Path) -> Path | None:
    """Retorna o snapshot completo e íntegro mais recente, se houver.

    Parameters
    ----------
    source_dir : Path
        Diretório com os snapshots datados.

    Returns
    -------
    Path | None
        Caminho do snapshot ou None.

    Examples
    --------
    >>> find_latest_snapshot(Path("data/bronze/olist"))  # doctest: +SKIP
    """
    for snapshot in sorted(source_dir.glob("*Z"), reverse=True):
        manifest_path = snapshot / "manifest.json"
        if not manifest_path.exists():
            continue
        files = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
        if all(
            (snapshot / name).exists() and compute_sha256(snapshot / name) == digest
            for name, digest in files.items()
        ):
            return snapshot
        logger.warning(f"Snapshot corrompido ignorado: {snapshot}")
    return None


def _write_stream(
    client: httpx.Client, url: str, target: Path, auth: tuple[str, str] | None
) -> int:
    """Grava o corpo da resposta em disco e devolve o status HTTP."""
    with client.stream("GET", url, auth=auth or httpx.USE_CLIENT_DEFAULT) as response:
        if response.status_code in RETRYABLE_STATUS:
            return response.status_code
        response.raise_for_status()
        with target.open("wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)
        return response.status_code


def _fetch_with_retry(
    client: httpx.Client,
    url: str,
    target: Path,
    auth: tuple[str, str] | None,
    *,
    max_attempts: int = 5,
    base_delay: float = 2.0,
) -> None:
    """Baixa com backoff exponencial para erros transitórios; 4xx falha na hora."""
    for attempt in range(1, max_attempts + 1):
        try:
            status = _write_stream(client, url, target, auth)
            if status not in RETRYABLE_STATUS:
                return
            reason = f"HTTP {status}"
        except httpx.TransportError as exc:
            reason = type(exc).__name__
        if attempt < max_attempts:
            delay = base_delay * 2 ** (attempt - 1) + random.uniform(0, base_delay)  # nosec B311
            logger.warning(f"{reason}; tentativa {attempt}/{max_attempts}, aguardando {delay:.1f}s")
            time.sleep(delay)
    raise httpx.HTTPError(f"Falha persistente ({reason}) ao baixar {url}")


def download_dataset(
    dataset: str,
    bronze_dir: Path,
    license_id: str,
    terms_url: str,
    *,
    force: bool = False,
    transport: httpx.BaseTransport | None = None,
    base_delay: float = 2.0,
) -> Path:
    """Baixa o dataset para um snapshot imutável, reutilizando o cache local.

    Parameters
    ----------
    dataset : str
        Identificador ``dono/nome`` no Kaggle.
    bronze_dir : Path
        Raiz dos dados brutos.
    license_id : str
        Licença registrada no manifesto.
    terms_url : str
        Página com os termos de uso.
    force : bool, optional
        Cria um novo snapshot mesmo havendo cache, by default False.
    transport : httpx.BaseTransport | None, optional
        Transporte alternativo (testes), by default None.
    base_delay : float, optional
        Espera base entre tentativas, by default 2.0.

    Returns
    -------
    Path
        Diretório do snapshot.

    Raises
    ------
    ValueError
        Se faltarem credenciais ou arquivos esperados no pacote.
    httpx.HTTPError
        Se o download falhar.

    Examples
    --------
    >>> download_dataset("olistbr/brazilian-ecommerce", Path("data/bronze"),
    ...                  "CC-BY-NC-SA-4.0", "https://kaggle.com")  # doctest: +SKIP
    """
    source_dir = bronze_dir / "olist"
    cached = find_latest_snapshot(source_dir)
    if cached and not force:
        logger.info(f"Usando cache local: {cached}")
        return cached

    headers, auth = build_auth(os.environ)
    collected_at = datetime.now(timezone.utc)
    final_dir = source_dir / collected_at.strftime("%Y-%m-%dT%H%M%S%fZ")
    tmp_dir = final_dir.with_name(final_dir.name + ".partial")
    tmp_dir.mkdir(parents=True)
    archive = tmp_dir / "dataset.zip"
    url = API_URL.format(dataset=dataset)
    with httpx.Client(
        headers=headers,
        timeout=httpx.Timeout(60.0, connect=10.0),
        follow_redirects=True,
        transport=transport,
    ) as client:
        _fetch_with_retry(client, url, archive, auth, base_delay=base_delay)

    with zipfile.ZipFile(archive) as zipped:
        missing = sorted(set(EXPECTED_FILES) - set(zipped.namelist()))
        if missing:
            raise ValueError(f"Arquivos ausentes no pacote do Kaggle: {missing}")
        for name in EXPECTED_FILES:  # só os nomes esperados: evita path traversal
            zipped.extract(name, tmp_dir)

    manifest = {
        "source": dataset,
        "url": url,
        "collected_at": collected_at.isoformat(),
        "license": license_id,
        "terms_url": terms_url,
        "files": {name: compute_sha256(tmp_dir / name) for name in (*EXPECTED_FILES, archive.name)},
    }
    (tmp_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tmp_dir.rename(final_dir)
    logger.info(f"Snapshot gravado em {final_dir} (licença {license_id})")
    return final_dir
