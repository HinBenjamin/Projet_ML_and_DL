"""Quantify what lineage-grouped splitting costs, and therefore what it prevents.

Same data, same model, same folds, same seeds. The only difference is whether
the fold boundaries respect MLST lineages. Reported metric is PR-AUC on the
held-out fold, from raw probabilities: no calibration, no threshold, so the
split is the only thing that varies.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from amr.config import load_config
from amr.data.loader import load_splits
from amr.models import make_model

SEEDS = (42, 43, 44)
N_SPLITS = 5
FAMILIES = ("lasso", "xgboost")


def folds(kind: str, y: np.ndarray, groups: np.ndarray, seed: int):
    if kind == "grouped":
        splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros((len(y), 1)), y, groups))
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros((len(y), 1)), y))


def main() -> None:
    config = load_config("configs/ciprofloxacin.yaml")
    splits = load_splits(config)
    X = splits.train.X
    y = splits.train.y.to_numpy()
    groups = splits.train.groups.to_numpy()
    print(f"train: {X.shape[0]} isolates, {X.shape[1]} features, {int(y.sum())} resistant")
    print(f"lineages: {len(set(groups))}\n", flush=True)

    # The mechanism, before any model: how much lineage overlap each scheme leaves.
    for kind in ("grouped", "random"):
        shared = []
        for seed in SEEDS:
            for train_idx, test_idx in folds(kind, y, groups, seed):
                shared.append(len(set(groups[train_idx]) & set(groups[test_idx])))
        print(
            f"{kind:8s}: lineages present on both sides of a fold — "
            f"mean {np.mean(shared):.1f}, max {max(shared)}"
        )
    print(flush=True)

    results: dict[tuple[str, str], list[float]] = {}
    for family in FAMILIES:
        params = dict(getattr(config.models, family))
        for kind in ("grouped", "random"):
            scores: list[float] = []
            started = time.time()
            for seed in SEEDS:
                for train_idx, test_idx in folds(kind, y, groups, seed):
                    model = make_model(family, params, seed=seed)
                    model.fit(X.iloc[train_idx], y[train_idx])
                    proba = model.predict_proba(X.iloc[test_idx])[:, 1]
                    scores.append(float(average_precision_score(y[test_idx], proba)))
            results[(family, kind)] = scores
            print(
                f"{family:14s} {kind:8s} PR-AUC {np.mean(scores):.4f} "
                f"± {np.std(scores, ddof=1):.4f}  "
                f"({len(scores)} folds, {time.time() - started:.0f} s)",
                flush=True,
            )

    print("\n--- inflation from ignoring lineages ---")
    for family in FAMILIES:
        grouped = np.mean(results[(family, "grouped")])
        random_ = np.mean(results[(family, "random")])
        print(
            f"{family:14s} grouped {grouped:.4f} -> random {random_:.4f}  "
            f"(+{random_ - grouped:+.4f}, {(random_ - grouped) / grouped * 100:+.1f} %)"
        )

    print("\n--- per fold, for inspection ---")
    for key, scores in results.items():
        print(f"{key[0]:14s} {key[1]:8s} " + " ".join(f"{s:.3f}" for s in scores))


if __name__ == "__main__":
    main()
