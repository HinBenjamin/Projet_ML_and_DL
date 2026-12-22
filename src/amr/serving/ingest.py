from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

FEATURE_COLUMN = "feature"
PRESENT_VALUES = {"1", "1.0", "true", "yes", "present"}
ABSENT_VALUES = {"0", "0.0", "false", "no", "absent", ""}


class IngestError(ValueError):
    """The submitted file cannot be read as a list of mutations."""


def read_mutation_list(path: str | Path) -> list[str]:
    """Read the mutations an isolate carries, as names from the training schema.

    Accepts a plain text file with one name per line (# comments allowed), or a
    CSV/TSV with a `feature` column and, optionally, a presence column.

    This takes annotated mutation names, not raw VCF or FASTA. Mapping a VCF to
    these names needs the annotation pipeline that produced the training
    columns; guessing it here would silently mislabel isolates.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise IngestError(f"No such file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        frame = pd.read_csv(file_path, sep="\t" if suffix == ".tsv" else ",")
        return _from_frame(frame, file_path)
    if suffix in {".txt", ".list", ""}:
        lines = file_path.read_text(encoding="utf-8").splitlines()
        return _clean(
            line.strip() for line in lines if line.strip() and not line.startswith("#")
        )
    raise IngestError(
        f"Unsupported extension {suffix!r}: expected .txt, .list, .csv or .tsv"
    )


def _from_frame(frame: pd.DataFrame, file_path: Path) -> list[str]:
    if FEATURE_COLUMN not in frame.columns:
        raise IngestError(
            f"{file_path} has no {FEATURE_COLUMN!r} column (found: {list(frame.columns)})"
        )
    presence_columns = [
        column for column in frame.columns if column.lower() in {"present", "value"}
    ]
    if presence_columns:
        column = presence_columns[0]
        keep = frame[column].astype(str).str.strip().str.lower()
        unexpected = sorted(set(keep) - PRESENT_VALUES - ABSENT_VALUES)
        if unexpected:
            raise IngestError(
                f"{file_path} column {column!r} holds non-binary values: {unexpected[:5]}"
            )
        frame = frame[keep.isin(PRESENT_VALUES)]
    return _clean(frame[FEATURE_COLUMN].astype(str))


def _clean(names: object) -> list[str]:
    seen: dict[str, None] = {}
    for name in names:  # type: ignore[attr-defined]
        stripped = str(name).strip()
        if stripped:
            seen.setdefault(stripped, None)
    return list(seen)


def unknown_features(
    features: Sequence[str], feature_schema: Sequence[str]
) -> list[str]:
    """Names absent from the training schema, for reporting before a prediction."""
    known = set(feature_schema)
    return sorted({name for name in features if name not in known})
