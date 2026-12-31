"""Testes da ingestão com transporte HTTP simulado."""

import io
import json
import zipfile

import httpx
import pytest

from data.downloader import EXPECTED_FILES, build_auth, download_dataset

ARGS = ("olistbr/brazilian-ecommerce",)


def build_zip(names=EXPECTED_FILES) -> bytes:
    """Zip mínimo com os arquivos informados."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name in names:
            zipped.writestr(name, "a,b\n1,2\n")
    return buffer.getvalue()


def run_download(bronze_dir, handler, **kwargs):
    """Chama o download com o transporte simulado."""
    return download_dataset(
        *ARGS,
        bronze_dir,
        "CC-BY-NC-SA-4.0",
        "https://kaggle.com",
        transport=httpx.MockTransport(handler),
        base_delay=0.0,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def token(monkeypatch):
    """Credencial fictícia."""
    monkeypatch.setenv("KAGGLE_API_TOKEN", "token-de-teste")


@pytest.mark.smoke
def test_build_auth_requires_credentials():
    with pytest.raises(ValueError, match="KAGGLE"):
        build_auth({})
    assert build_auth({"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"})[1] == ("u", "k")


def test_download_is_idempotent_and_retries(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=build_zip())

    first = run_download(tmp_path, handler)
    second = run_download(tmp_path, handler)

    assert first == second
    assert len(calls) == 2  # 503 + sucesso; a segunda execução usa o cache
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["license"] == "CC-BY-NC-SA-4.0"
    assert set(EXPECTED_FILES) <= set(manifest["files"])


def test_force_creates_new_snapshot(tmp_path):
    def handler(request):
        return httpx.Response(200, content=build_zip())

    first = run_download(tmp_path, handler)
    second = run_download(tmp_path, handler, force=True)

    assert first != second
    assert first.exists()


def test_authentication_error_fails_without_retry(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401)

    with pytest.raises(httpx.HTTPStatusError):
        run_download(tmp_path, handler)
    assert len(calls) == 1


def test_missing_files_are_rejected(tmp_path):
    def handler(request):
        return httpx.Response(200, content=build_zip(EXPECTED_FILES[:1]))

    with pytest.raises(ValueError, match="ausentes"):
        run_download(tmp_path, handler)


def test_persistent_server_error_raises(tmp_path):
    with pytest.raises(httpx.HTTPError, match="persistente"):
        run_download(tmp_path, lambda request: httpx.Response(500))
