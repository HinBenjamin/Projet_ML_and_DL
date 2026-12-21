from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def splits_hash(splits_dir: Path) -> str:
    directory = Path(splits_dir)
    files = sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and p.suffix == ".parquet"
        and p.name.startswith(("X_", "y_", "metadata_"))
    )
    lines = "".join(f"{path.name}:{sha256_file(path)}\n" for path in files)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()
