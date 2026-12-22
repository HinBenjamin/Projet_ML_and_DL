from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def prediction_record(
    *,
    request_id: str,
    n_features_present: int,
    monitored_features: Sequence[str],
    probability: float,
    label: int,
    threshold: float,
    model_name: str,
    model_version: int,
    model_alias: str,
    latency_ms: float,
) -> dict[str, Any]:
    """One prediction, as the drift monitor will read it back.

    monitored_features holds the mutations this isolate carries among the ones
    drift is tracked on, in full. Logging the isolate's whole mutation list
    instead would mean capping it -- a genome carries thousands of accessory
    genes -- and a capped list makes every prevalence it feeds unusable.
    """
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "request_id": request_id,
        "n_features_present": int(n_features_present),
        "monitored_features": sorted(monitored_features),
        "probability": float(probability),
        "label": int(label),
        "threshold": float(threshold),
        "model_name": model_name,
        "model_version": int(model_version),
        "model_alias": model_alias,
        "latency_ms": round(float(latency_ms), 3),
    }


def append_prediction(path: str | Path, record: dict[str, Any]) -> Path:
    """Append one JSON object per line."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return target


def read_predictions(path: str | Path) -> list[dict[str, Any]]:
    """Read the log back, skipping lines a crashed writer left half-written."""
    target = Path(path)
    if not target.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError:
            continue
    return records
