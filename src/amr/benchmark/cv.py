from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from amr.config import AppConfig
from amr.data.loader import Splits
from amr.evaluation.calibration import ProbabilityCalibrator
from amr.evaluation.metrics import best_threshold, binary_metrics
from amr.models import FAMILIES, STOCHASTIC_FAMILIES, make_model, param_grid

METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc",
    "brier",
)


@dataclass(frozen=True)
class BenchmarkResult:
    folds: pd.DataFrame
    summary: pd.DataFrame
    winner: str
    calibration_method: str


def outer_grouped_splits(
    y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy = np.zeros((len(y), 1))
    return [
        (np.asarray(train_idx), np.asarray(test_idx))
        for train_idx, test_idx in splitter.split(dummy, y, groups)
    ]


def inner_grouped_split(
    y: np.ndarray, groups: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    # StratifiedGroupKFold only takes an integer fold count; round(1/fraction) is the closest.
    n_splits = max(2, int(round(1.0 / fraction)))
    fit_idx, val_idx = next(
        iter(
            StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
                np.zeros((len(y), 1)), y, groups
            )
        )
    )
    return np.asarray(fit_idx), np.asarray(val_idx)


def select_on_inner(
    family: str,
    params: Mapping[str, Any],
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_inner: pd.DataFrame,
    y_inner: np.ndarray,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    """Fit every candidate on X_fit, keep the one with the best inner PR-AUC.

    This is what makes the cross-validation nested: the outer fold never takes
    part in choosing hyperparameters, so the metric it reports still measures
    the whole procedure. A config with no list values yields one candidate and
    this costs exactly one fit, as before.

    The inner split also carries the calibrator and the threshold, so those are
    fitted on data that picked the hyperparameters. That inflates the inner
    numbers, never the outer ones, which are the numbers reported.
    """
    best_model: Any = None
    best_params: dict[str, Any] = {}
    best_score = -np.inf
    for candidate in param_grid(params):
        model = make_model(family, candidate, seed=seed)
        model.fit(X_fit, y_fit)
        if len(np.unique(y_inner)) < 2:  # nothing to score; first candidate wins
            return model, candidate
        score = float(average_precision_score(y_inner, model.predict_proba(X_inner)[:, 1]))
        if score > best_score:
            best_model, best_params, best_score = model, candidate, score
    return best_model, best_params


def run_benchmark(
    config: AppConfig,
    splits: Splits,
    *,
    families: Sequence[str] | None = None,
) -> BenchmarkResult:
    selected = list(FAMILIES) if families is None else list(families)
    unknown = [family for family in selected if family not in FAMILIES]
    if unknown:
        raise ValueError(f"Unknown model families: {unknown}")

    train = splits.train
    X = train.X
    y = train.y.to_numpy()
    groups = train.groups.to_numpy()
    outer_splits = outer_grouped_splits(
        y, groups, config.benchmark.n_splits, config.benchmark.final_seed
    )
    methods = list(config.calibration.methods)
    rows: list[dict[str, Any]] = []

    for family in selected:
        params = dict(getattr(config.models, family))
        seeds = (
            list(config.benchmark.seeds)
            if family in STOCHASTIC_FAMILIES
            else [config.benchmark.final_seed]
        )
        for seed in seeds:
            for fold, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
                X_outer_train = X.iloc[outer_train_idx]
                y_outer_train = y[outer_train_idx]
                groups_outer_train = groups[outer_train_idx]
                fit_idx, inner_idx = inner_grouped_split(
                    y_outer_train,
                    groups_outer_train,
                    config.benchmark.inner_val_fraction,
                    config.benchmark.final_seed + fold,
                )
                X_fit = X_outer_train.iloc[fit_idx]
                y_fit = y_outer_train[fit_idx]
                X_inner = X_outer_train.iloc[inner_idx]
                y_inner = y_outer_train[inner_idx]
                X_outer = X.iloc[outer_test_idx]
                y_outer = y[outer_test_idx]

                model, chosen = select_on_inner(
                    family, params, X_fit, y_fit, X_inner, y_inner, int(seed)
                )
                proba_inner = model.predict_proba(X_inner)[:, 1]
                proba_outer = model.predict_proba(X_outer)[:, 1]

                for method in methods:
                    calibrator = ProbabilityCalibrator(method).fit(proba_inner, y_inner)
                    calibrated_inner = calibrator.transform(proba_inner)
                    threshold = best_threshold(y_inner, calibrated_inner)
                    calibrated_outer = calibrator.transform(proba_outer)
                    metrics = binary_metrics(y_outer, calibrated_outer, threshold)
                    rows.append(
                        {
                            "family": family,
                            "seed": int(seed),
                            "fold": fold,
                            "method": method,
                            "threshold": threshold,
                            "params": json.dumps(chosen, sort_keys=True),
                            **{name: metrics[name] for name in METRIC_NAMES},
                        }
                    )

    folds = pd.DataFrame(rows)
    unique_folds = folds.drop_duplicates(["family", "seed", "fold"])
    pr_auc_by_family = unique_folds.groupby("family")["pr_auc"].mean()
    winner = str(pr_auc_by_family.idxmax())

    winner_folds = folds[folds["family"] == winner]
    brier_by_method = winner_folds.groupby("method")["brier"].mean()
    calibration_method = str(brier_by_method.idxmin())

    chosen = folds[folds["method"] == calibration_method]
    summary_rows: list[dict[str, Any]] = []
    for (family, seed), group in chosen.groupby(["family", "seed"], sort=True):
        row: dict[str, Any] = {
            "family": str(family),
            "seed": int(seed),
            "n_folds": int(len(group)),
        }
        for name in METRIC_NAMES:
            values = group[name].to_numpy(dtype=float)
            row[f"{name}_mean"] = float(values.mean())
            row[f"{name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(row)
    summary = (
        pd.DataFrame(summary_rows)
        .sort_values(["family", "seed"], kind="mergesort")
        .reset_index(drop=True)
    )
    folds = folds.sort_values(["family", "seed", "fold", "method"], kind="mergesort").reset_index(
        drop=True
    )

    return BenchmarkResult(
        folds=folds,
        summary=summary,
        winner=winner,
        calibration_method=calibration_method,
    )
