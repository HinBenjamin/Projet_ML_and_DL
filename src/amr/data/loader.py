from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from amr.config import AppConfig
from amr.data.schemas import validate_features, validate_labels, validate_metadata

REGEN_COMMAND = "uv run python -m amr.data.make_splits"


@dataclass(frozen=True)
class SplitData:
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series


@dataclass(frozen=True)
class Splits:
    train: SplitData
    val: SplitData
    test: SplitData


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing split file {path}. Regenerate splits with: {REGEN_COMMAND}"
        )
    return path


def _load_split(splits_dir: Path, split: str, config: AppConfig) -> SplitData:
    X = pd.read_parquet(_require(splits_dir / f"X_{split}.parquet"))
    y_frame = pd.read_parquet(_require(splits_dir / f"y_{split}.parquet"))
    meta = pd.read_parquet(_require(splits_dir / f"metadata_{split}.parquet"))

    validate_features(X)
    label_col = config.target if config.target in y_frame.columns else "y"
    if label_col not in y_frame.columns:
        raise ValueError(f"y_{split}.parquet has no '{config.target}' or 'y' column")
    y = pd.Series(y_frame[label_col].to_numpy(), name=config.target)
    validate_labels(y)
    validate_metadata(meta)

    if not len(X) == len(y) == len(meta):
        raise ValueError(
            f"Split {split} row mismatch: X={len(X)}, y={len(y)}, metadata={len(meta)}"
        )
    if config.groups_column not in meta.columns:
        raise ValueError(f"metadata_{split}.parquet has no '{config.groups_column}' column")
    groups = effective_groups(meta, config.groups_column)
    return SplitData(X=X.reset_index(drop=True), y=y, groups=groups)


def effective_groups(meta: pd.DataFrame, column: str) -> pd.Series:
    """Use MLST lineage, falling back to sra for 'unknown' (same rule as splits)."""
    values = meta[column].astype(str).reset_index(drop=True)
    if column == "mlst_group" and "sra" in meta.columns:
        sra = meta["sra"].astype(str).reset_index(drop=True)
        values = values.where(values != "unknown", sra)
    return values


def load_splits(config: AppConfig) -> Splits:
    splits_dir = Path(config.paths.splits_dir)
    return Splits(
        train=_load_split(splits_dir, "train", config),
        val=_load_split(splits_dir, "val", config),
        test=_load_split(splits_dir, "test", config),
    )
