from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

# Keeps log() finite when a rate is exactly 0 or 1, which is common here: a
# mutation can be absent from every isolate seen so far.
PSI_EPSILON = 1e-6
SCORE_ALERT_P_VALUE = 0.05
FEATURE_COLUMNS = ["feature", "reference_rate", "current_rate", "psi", "drifted"]


class DriftInputError(ValueError):
    """Not enough observations to say anything about drift."""


@dataclass(frozen=True)
class DriftReport:
    features: pd.DataFrame
    n_records: int
    n_usable: int
    n_monitored: int
    psi_threshold: float
    score_ks: float | None
    score_p_value: float | None
    alert: bool
    generated_at: str

    @property
    def drifted_features(self) -> list[str]:
        if self.features.empty:
            return []
        return [
            str(name) for name in self.features.loc[self.features["drifted"], "feature"]
        ]


def psi_binary(ref_rate: float, cur_rate: float) -> float:
    """Population Stability Index for one present/absent mutation.

    0 when the two prevalences match; above ~0.2 is the usual "investigate"
    line, which `drift.psi_threshold` in the config sets.
    """
    for name, rate in (("ref_rate", ref_rate), ("cur_rate", cur_rate)):
        if not 0.0 <= float(rate) <= 1.0:
            raise ValueError(f"{name} must be a rate in [0, 1], got {rate}")

    psi = 0.0
    for ref, cur in ((ref_rate, cur_rate), (1.0 - ref_rate, 1.0 - cur_rate)):
        clamped_ref = min(max(float(ref), PSI_EPSILON), 1.0)
        clamped_cur = min(max(float(cur), PSI_EPSILON), 1.0)
        psi += (clamped_cur - clamped_ref) * math.log(clamped_cur / clamped_ref)
    return float(psi)


def ks_statistic(
    reference: Sequence[float] | np.ndarray, current: Sequence[float] | np.ndarray
) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov on predicted probabilities."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise DriftInputError("KS needs a non-empty sample on both sides")
    result = ks_2samp(ref, cur)
    return float(result.statistic), float(result.pvalue)


def _current_rates(
    records: Sequence[Mapping[str, Any]], features: Sequence[str]
) -> tuple[dict[str, float], int]:
    """Prevalences over the records that actually carry a monitored list.

    A record written before `monitored_features` existed is not an isolate with
    no mutations: counting it as one would invent drift out of a format change.
    """
    counts = dict.fromkeys(features, 0)
    usable = 0
    for record in records:
        monitored = record.get("monitored_features")
        if monitored is None:
            continue
        usable += 1
        for name in monitored:
            if name in counts:
                counts[name] += 1
    if usable == 0:
        return dict.fromkeys(features, 0.0), 0
    return {name: counts[name] / usable for name in features}, usable


def compute_drift(
    reference_rates: Mapping[str, float],
    records: Sequence[Mapping[str, Any]],
    *,
    psi_threshold: float,
    reference_scores: Sequence[float] | np.ndarray | None = None,
) -> DriftReport:
    """Compare served predictions against the training reference.

    reference_rates maps each monitored mutation to its prevalence in the
    training split. records are prediction-log entries.
    """
    if not records:
        raise DriftInputError(
            "No prediction records to compare: serve some predictions first"
        )
    if not reference_rates:
        raise DriftInputError("No reference prevalences to compare against")

    features = list(reference_rates)
    current, n_usable = _current_rates(records, features)
    if n_usable == 0:
        raise DriftInputError(
            f"None of the {len(records)} record(s) carry a monitored_features "
            f"list: they predate drift monitoring. Serve new predictions first."
        )
    rows = []
    for name in features:
        psi = psi_binary(float(reference_rates[name]), current[name])
        rows.append(
            {
                "feature": name,
                "reference_rate": float(reference_rates[name]),
                "current_rate": current[name],
                "psi": psi,
                "drifted": psi > psi_threshold,
            }
        )
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS).sort_values(
        "psi", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    score_ks: float | None = None
    score_p_value: float | None = None
    if reference_scores is not None:
        scores = [
            float(record["probability"])
            for record in records
            if record.get("probability") is not None
        ]
        score_ks, score_p_value = ks_statistic(reference_scores, scores)

    alert = bool(frame["drifted"].any()) or (
        score_p_value is not None and score_p_value < SCORE_ALERT_P_VALUE
    )
    return DriftReport(
        features=frame,
        n_records=len(records),
        n_usable=n_usable,
        n_monitored=len(features),
        psi_threshold=float(psi_threshold),
        score_ks=score_ks,
        score_p_value=score_p_value,
        alert=alert,
        generated_at=datetime.now(UTC).isoformat(),
    )


def reference_rates_from_frame(
    X: pd.DataFrame, features: Sequence[str]
) -> dict[str, float]:
    """Prevalence of each monitored mutation in the training split."""
    missing = [name for name in features if name not in X.columns]
    if missing:
        raise DriftInputError(f"Features absent from the reference frame: {missing[:5]}")
    if len(X) == 0:
        raise DriftInputError("Reference frame is empty")
    return {name: float(X[name].mean()) for name in features}
