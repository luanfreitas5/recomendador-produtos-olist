"""Integração: preparação, diagnóstico e experimento com dados sintéticos."""

import pytest

from analysis.diagnostics import compute_diagnostics, run_diagnostics
from conftest import FakeEncoder
from data.loader import run_preparation
from main import main, run_step
from pipelines.experiment import run_experiment


def test_diagnostics_document(silver, tmp_path):
    diagnostics = run_diagnostics(silver[0], tmp_path)
    assert 0 < diagnostics.repeat_share <= 1
    assert 0 < diagnostics.product_sparsity < 1
    assert "## Conclusões" in (tmp_path / "diagnostico.md").read_text(encoding="utf-8")


def test_diagnostics_reject_empty(silver):
    with pytest.raises(ValueError, match="Sem interações"):
        compute_diagnostics(silver[0].clear())


def test_experiment_end_to_end(snapshot_dir, settings):
    run_preparation(snapshot_dir, settings.paths.silver)
    results = run_experiment(settings, encoder=FakeEncoder())

    assert set(results["models"]) == set(settings.models)
    assert 0 <= results["protocol"]["cold_item_share"] <= 1
    assert results["models"]["popularity_recent"]["delta"]["mean"] == 0
    assert results["feature_importance"]
    for name in ("resultados.md", "metrics/resultados.json", "figures/ndcg_por_modelo.png"):
        assert (settings.paths.reports / name).exists()


def test_run_step_requires_previous_stage(settings):
    with pytest.raises(FileNotFoundError):
        run_step("prepare", settings)
    with pytest.raises(ValueError, match="desconhecida"):
        run_step("outra", settings)


def test_main_returns_error_code(tmp_path, monkeypatch):
    monkeypatch.setattr("main.configure_logging", lambda level: None)
    assert main(["diagnose", "--config-dir", str(tmp_path / "inexistente")]) == 1
