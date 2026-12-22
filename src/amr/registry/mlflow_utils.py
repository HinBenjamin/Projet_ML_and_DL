from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from amr.config import AppConfig
from amr.data.hashing import sha256_file, splits_hash


def git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip()


def config_hash(config: AppConfig) -> str:
    return hashlib.sha256(config.model_dump_json().encode("utf-8")).hexdigest()


def dataset_sha256(config: AppConfig) -> str:
    path = Path(config.paths.processed)
    return sha256_file(path) if path.is_file() else "missing"


def split_sha256(config: AppConfig) -> str:
    return splits_hash(Path(config.paths.splits_dir))
