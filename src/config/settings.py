"""Configurações tipadas, carregadas dos YAML e validadas com Pydantic."""

import os
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = ("config.yaml", "paths.yaml", "model_params.yaml")


class StrictModel(BaseModel):
    """Base que rejeita chaves desconhecidas."""

    model_config = ConfigDict(extra="forbid")


class DownloadConfig(StrictModel):
    """Origem e licença do dataset."""

    dataset: str = Field(pattern=r"^[\w-]+/[\w-]+$")
    license_id: str
    terms_url: str


class SplitConfig(StrictModel):
    """Cortes temporais globais."""

    val_cutoff: date
    test_cutoff: date
    test_end: date

    @model_validator(mode="after")
    def validate_order(self) -> "SplitConfig":
        """Garante que os cortes são estritamente crescentes."""
        if not self.val_cutoff < self.test_cutoff < self.test_end:
            raise ValueError("Exige-se val_cutoff < test_cutoff < test_end")
        return self


class EvaluationConfig(StrictModel):
    """Parâmetros da avaliação offline."""

    k_values: list[int] = Field(min_length=1)
    primary_k: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    n_bootstrap: int = Field(gt=0)
    confidence_level: float = Field(gt=0, lt=1)
    exclude_seen: bool
    cold_item_fraction: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def validate_primary_k(self) -> "EvaluationConfig":
        """Garante que o k principal está na lista de k."""
        if self.primary_k not in self.k_values or min(self.k_values) <= 0:
            raise ValueError("primary_k deve estar em k_values, todos positivos")
        return self


class EmbeddingConfig(StrictModel):
    """Modelo de sentence-transformers."""

    model_name: str
    batch_size: int = Field(gt=0)


class ExperimentConfig(StrictModel):
    """Rastreamento no MLflow."""

    enabled: bool
    name: str
    tracking_uri: str


class RankerConfig(StrictModel):
    """Parâmetros fixos do ranqueador híbrido."""

    label_window_days: int = Field(gt=0)
    max_train_queries: int = Field(gt=0)
    candidates_per_source: int = Field(gt=0)
    window_days: int = Field(gt=0)
    learning_rate: float = Field(gt=0, le=1)
    min_child_samples: int = Field(gt=0)


class PathsConfig(StrictModel):
    """Diretórios, relativos à raiz do projeto."""

    bronze: Path
    silver: Path
    gold: Path
    reports: Path
    docs: Path


class Settings(StrictModel):
    """Configuração completa do projeto."""

    version: str
    seed: int
    download: DownloadConfig
    split: SplitConfig
    evaluation: EvaluationConfig
    embeddings: EmbeddingConfig
    experiment: ExperimentConfig
    ranker: RankerConfig
    paths: PathsConfig
    models: dict[str, dict[str, list[int | float]]]


def load_settings(config_dir: Path = ROOT / "configs", root_dir: Path = ROOT) -> Settings:
    """Lê os YAML, aplica variáveis de ambiente e valida o resultado.

    Parameters
    ----------
    config_dir : Path, optional
        Diretório dos YAML, by default ``configs/``.
    root_dir : Path, optional
        Raiz usada para resolver caminhos relativos, by default a raiz do repositório.

    Returns
    -------
    Settings
        Configuração validada, com caminhos absolutos.

    Raises
    ------
    FileNotFoundError
        Se algum YAML não existir.
    pydantic.ValidationError
        Se houver chave desconhecida ou valor inválido.

    Examples
    --------
    >>> settings = load_settings()
    """
    load_dotenv(root_dir / ".env")
    raw: dict[str, Any] = {}
    for name in CONFIG_FILES:
        raw |= yaml.safe_load((config_dir / name).read_text(encoding="utf-8"))
    if uri := os.getenv("MLFLOW_TRACKING_URI"):
        raw["experiment"]["tracking_uri"] = uri
    raw["paths"] = {key: root_dir / value for key, value in raw["paths"].items()}
    return Settings(**raw)
