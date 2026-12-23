from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(StrictModel):
    processed: Path
    splits_dir: Path
    predictions_log: Path
    reports_dir: Path


class RawConfig(StrictModel):
    """Inputs the cleaning step reads, before any parquet exists.

    Optional: the shipped configs start at an already-cleaned parquet, and
    adding a required field here would stop them loading.
    """

    vcf: Path
    csv: Path
    # Defaults mirror add_qrdr_snps.py, so wiring it up changes no behaviour.
    min_carriers: int = Field(default=5, ge=0)
    max_carriers: int = Field(default=0, ge=0)


class BenchmarkConfig(StrictModel):
    n_splits: int = Field(ge=2)
    inner_val_fraction: float = Field(gt=0, lt=1)
    seeds: list[int] = Field(min_length=1)
    final_seed: int


class ModelsConfig(StrictModel):
    lasso: dict[str, Any]
    pca_lr: dict[str, Any]
    pls_lr: dict[str, Any]
    random_forest: dict[str, Any]
    xgboost: dict[str, Any]
    baseline_tree: dict[str, Any] = Field(default_factory=lambda: {"max_depth": 2})


class GateConfig(StrictModel):
    min_pr_auc_cv: float = Field(ge=0, le=1)
    max_brier_calibrated_cv: float = Field(ge=0, le=1)
    min_recall_cv: float = Field(ge=0, le=1)


class CalibrationConfig(StrictModel):
    methods: list[Literal["sigmoid", "isotonic"]] = Field(min_length=1)


class RegistryConfig(StrictModel):
    model_name: str
    experiment_name: str


class ServingConfig(StrictModel):
    antibiotic: str
    explain_top_k: int = Field(ge=1)


class DriftConfig(StrictModel):
    psi_threshold: float = Field(gt=0)
    top_n_features: int = Field(ge=1)


class AppConfig(StrictModel):
    dataset: str
    paths: PathsConfig
    raw: RawConfig | None = None
    target: str = "y"
    groups_column: str = "mlst_group"
    n_features: int = Field(ge=1)
    benchmark: BenchmarkConfig
    models: ModelsConfig
    gate: GateConfig
    calibration: CalibrationConfig
    registry: RegistryConfig
    serving: ServingConfig
    drift: DriftConfig


def load_config(path: str | Path = "configs/ciprofloxacin.yaml") -> AppConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return AppConfig.model_validate(raw)
