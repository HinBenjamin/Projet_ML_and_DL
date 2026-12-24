from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    recall_score,
    roc_auc_score,
)

from amr.benchmark.cv import inner_grouped_split, select_on_inner
from amr.config import AppConfig
from amr.data.hashing import sha256_file, splits_hash
from amr.data.loader import Splits
from amr.evaluation.bootstrap import bootstrap_ci
from amr.evaluation.calibration import (
    VALID_METHODS,
    Method,
    ProbabilityCalibrator,
)
from amr.evaluation.metrics import best_threshold, binary_metrics
from amr.evaluation.subgroups import subgroup_metrics
from amr.explain.shap_explainer import UnsupportedExplainerError, explain_global
from amr.models import BASELINE_FAMILY, FAMILIES, make_model, param_grid

SHAP_COLUMNS = ["feature", "mean_abs_shap"]


@dataclass
class Candidate:
    family: str
    seed: int
    calibration_method: str
    model: Any
    calibrator: ProbabilityCalibrator
    threshold: float
    feature_schema: list[str]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    test_ci: dict[str, tuple[float, float]]
    subgroups: pd.DataFrame
    shap_global: pd.DataFrame
    config_hash: str
    dataset_sha256: str
    split_sha256: str

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.feature_schema:
            raise ValueError("X columns must match feature_schema and order")
        raw = self.model.predict_proba(X)[:, 1]
        return self.calibrator.transform(raw)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


BASELINE_METRICS = ("pr_auc_mean", "f1_mean")


class HasSummary(Protocol):
    """Tout ce que ces deux fonctions lisent d'un résultat de benchmark.

    Une chaîne qui a sauté le benchmark relit le résumé depuis le CSV : elle
    n'a pas de BenchmarkResult à offrir, seulement sa table.
    """

    @property
    def summary(self) -> pd.DataFrame: ...


def baseline_gap(result: HasSummary) -> dict[str, Any] | None:
    """How far the best learned model is above a depth-2 tree, or None.

    Reports PR-AUC and F1 together on purpose. PR-AUC flatters a continuous
    model here: a depth-2 tree emits at most four distinct probabilities, so it
    cannot rank within a leaf whatever its decisions are worth. F1 is measured
    at the decision the user actually deploys.

    This baseline is mechanical, so it is a floor, not a ceiling. A rule written
    by someone who knows the biology can be much stronger: on ciprofloxacin
    "at least 2 of gyrA Ser83Leu, Asp87Asn, parC Ser80Ile" reproduces the
    deployed model exactly, while the fitted tree here does not.
    """
    # Reporting must never break a finished benchmark: a summary that does not
    # carry these columns simply gets no comparison.
    if not set(BASELINE_METRICS) <= set(result.summary.columns):
        return None
    means = result.summary.groupby("family")[list(BASELINE_METRICS)].mean()
    if BASELINE_FAMILY not in means.index:
        return None
    candidates = means.drop(labels=[BASELINE_FAMILY])
    if candidates.empty:
        return None
    winner = str(candidates["pr_auc_mean"].idxmax())
    return {
        "winner": winner,
        **{
            metric: (
                float(candidates.loc[winner, metric]),
                float(means.loc[BASELINE_FAMILY, metric]),
            )
            for metric in BASELINE_METRICS
        },
    }


def select_winner(result: HasSummary) -> str:
    if result.summary.empty:
        raise ValueError("Benchmark summary is empty")
    means = result.summary.groupby("family")["pr_auc_mean"].mean()
    candidates = means.drop(labels=[BASELINE_FAMILY], errors="ignore")
    if candidates.empty:
        raise ValueError("Benchmark summary holds only the baseline family")
    winner = str(candidates.idxmax())
    baseline = means.get(BASELINE_FAMILY)
    if baseline is not None and baseline >= candidates.max():
        warnings.warn(
            f"A depth-2 decision tree scores {baseline:.4f} PR-AUC against "
            f"{candidates.max():.4f} for {winner}: the learned model earns "
            "nothing on this dataset. Prefer the rule over the pipeline.",
            stacklevel=2,
        )
    return winner


def _fit_final_model(
    config: AppConfig,
    splits: Splits,
    family: str,
) -> Any:
    params = dict(getattr(config.models, family))
    seed = config.benchmark.final_seed
    X = splits.train.X
    y = splits.train.y.to_numpy()

    chosen = param_grid(params)[0]
    if len(param_grid(params)) > 1:
        # Same choice the outer folds measured, made on an inner split of train
        # so val stays untouched for the calibrator and the threshold.
        fit_idx, inner_idx = inner_grouped_split(
            y, splits.train.groups.to_numpy(), config.benchmark.inner_val_fraction, seed
        )
        _, chosen = select_on_inner(
            family, params, X.iloc[fit_idx], y[fit_idx], X.iloc[inner_idx], y[inner_idx], seed
        )
    model = make_model(family, chosen, seed=seed)
    model.fit(X, y)  # refit on all of train once the setting is fixed
    return model


def train_candidate(
    config: AppConfig,
    splits: Splits,
    *,
    family: str,
    calibration_method: str,
) -> Candidate:
    if family not in FAMILIES:
        raise ValueError(f"Unknown model family: {family!r}")
    if calibration_method not in VALID_METHODS:
        raise ValueError(f"Unknown calibration method: {calibration_method!r}")

    model = _fit_final_model(config, splits, family)
    seed = config.benchmark.final_seed

    y_val = splits.val.y.to_numpy()
    raw_val = model.predict_proba(splits.val.X)[:, 1]
    calibrator = ProbabilityCalibrator(cast(Method, calibration_method)).fit(raw_val, y_val)

    calibrated_val = calibrator.transform(raw_val)
    threshold = best_threshold(y_val, calibrated_val)
    val_metrics = binary_metrics(y_val, calibrated_val, threshold)

    y_test = splits.test.y.to_numpy()
    raw_test = model.predict_proba(splits.test.X)[:, 1]
    calibrated_test = calibrator.transform(raw_test)
    test_metrics = binary_metrics(y_test, calibrated_test, threshold)

    def _f1(y: np.ndarray, p: np.ndarray) -> float:
        return float(f1_score(y, (p >= threshold).astype(int), zero_division=0))

    def _recall(y: np.ndarray, p: np.ndarray) -> float:
        return float(recall_score(y, (p >= threshold).astype(int), zero_division=0))

    ci_functions: dict[str, Any] = {
        "pr_auc": average_precision_score,
        "roc_auc": roc_auc_score,
        "brier": brier_score_loss,
        "f1": _f1,
        "recall": _recall,
    }
    test_ci = {
        name: bootstrap_ci(y_test, calibrated_test, fn, n_resamples=1000, seed=seed)
        for name, fn in ci_functions.items()
    }

    subgroups = subgroup_metrics(
        y_test,
        calibrated_test,
        splits.test.groups.to_numpy(),
        threshold,
        min_size=30,
    )
    try:
        shap_global = explain_global(model, splits.val.X, seed=seed)
    except UnsupportedExplainerError:
        shap_global = pd.DataFrame(columns=SHAP_COLUMNS)

    processed = Path(config.paths.processed)
    dataset_sha256 = sha256_file(processed) if processed.is_file() else "missing"
    return Candidate(
        family=family,
        seed=seed,
        calibration_method=calibration_method,
        model=model,
        calibrator=calibrator,
        threshold=float(threshold),
        feature_schema=list(splits.train.X.columns),
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_ci=test_ci,
        subgroups=subgroups,
        shap_global=shap_global,
        config_hash=hashlib.sha256(config.model_dump_json().encode("utf-8")).hexdigest(),
        dataset_sha256=dataset_sha256,
        split_sha256=splits_hash(Path(config.paths.splits_dir)),
    )


def save_candidate(candidate: Candidate, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, target)
    return target


def load_candidate(path: str | Path) -> Candidate:
    loaded = joblib.load(Path(path))
    if not isinstance(loaded, Candidate):
        raise TypeError(f"{path} does not contain an amr Candidate artifact")
    return loaded
