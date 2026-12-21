import shutil
from pathlib import Path

import pandas as pd
import pytest

from amr.config import load_config
from amr.data.hashing import sha256_file, splits_hash
from amr.data.loader import load_splits
from amr.data.schemas import validate_features, validate_labels

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")


def test_load_splits_real_counts():
    splits = load_splits(load_config(CONFIG_PATH))
    assert (len(splits.train.X), len(splits.val.X), len(splits.test.X)) == (4074, 932, 929)
    assert splits.train.X.shape[1] == 20929
    assert (int(splits.train.y.sum()), int(splits.val.y.sum()), int(splits.test.y.sum())) == (
        975,
        156,
        154,
    )
    assert len(splits.train.groups) == 4074
    assert set(splits.train.y.unique()) <= {0, 1}


def test_load_splits_requires_metadata(tmp_path):
    src = Path("data/splits_snp_3way")
    for split in ("train", "val", "test"):
        for prefix in ("X", "y"):
            shutil.copy(src / f"{prefix}_{split}.parquet", tmp_path / f"{prefix}_{split}.parquet")
    cfg = load_config(CONFIG_PATH).model_copy(
        update={"paths": load_config(CONFIG_PATH).paths.model_copy(update={"splits_dir": tmp_path})}
    )
    with pytest.raises(FileNotFoundError, match="make_splits"):
        load_splits(cfg)


def test_validate_features_rejects_non_binary():
    with pytest.raises(ValueError):
        validate_features(pd.DataFrame({"a": [0, 2]}))


def test_validate_features_rejects_nan():
    with pytest.raises(ValueError):
        validate_features(pd.DataFrame({"a": [0.0, float("nan")]}))


def test_validate_labels_rejects_non_binary():
    with pytest.raises(ValueError):
        validate_labels(pd.Series([0, 1, 2]))


def test_sha256_file_is_stable_and_detects_changes(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hello")
    digest = sha256_file(f)
    assert len(digest) == 64
    f.write_text("hello!")
    assert sha256_file(f) != digest


def test_splits_hash_detects_change(tmp_path):
    for name in ("X_train.parquet", "y_train.parquet", "metadata_train.parquet"):
        (tmp_path / name).write_bytes(b"same")
    h1 = splits_hash(tmp_path)
    (tmp_path / "X_train.parquet").write_bytes(b"changed")
    assert splits_hash(tmp_path) != h1
