"""Compare the pipeline against a depth-2 tree under the SAME folds.

A single train/test comparison cannot settle this. On cefotaxime the
cross-validated PR-AUC of the winning model is 0.408 +/- 0.221 across folds:
the fold-to-fold spread is larger than any gap a one-shot comparison reports,
which is why the earlier cross-antibiotic sweep flipped sign when the split
changed. Same folds, same seeds, paired comparison, or the number means nothing.

Usage: python experiments/baseline_under_cv.py configs/cefotaxime.yaml
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from amr.config import load_config
from amr.data.loader import load_splits
from amr.models import make_model


def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/cefotaxime.yaml"
    config = load_config(config_path)
    splits = load_splits(config)
    X, y = splits.train.X, splits.train.y.to_numpy()
    groups = splits.train.groups.to_numpy()
    winner = config.dataset
    print(f"{winner}: {X.shape[0]} isolates, {X.shape[1]} features, {int(y.sum())} resistant")

    rows = []
    for seed in config.benchmark.seeds:
        splitter = StratifiedGroupKFold(
            n_splits=config.benchmark.n_splits, shuffle=True, random_state=seed
        )
        for fold, (tr, te) in enumerate(splitter.split(X, y, groups)):
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
            if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                continue
            models = {
                "xgboost": make_model("xgboost", {}, seed=seed),
                "lasso": make_model("lasso", dict(config.models.lasso), seed=seed),
                "tree_depth2": DecisionTreeClassifier(max_depth=2, random_state=seed),
            }
            scores = {}
            for name, model in models.items():
                model.fit(Xtr, ytr)
                scores[name] = float(average_precision_score(yte, model.predict_proba(Xte)[:, 1]))
            rows.append({"seed": seed, "fold": fold, **scores})
            print(
                f"  seed {seed} fold {fold}: "
                + " ".join(f"{k}={v:.3f}" for k, v in scores.items()),
                flush=True,
            )

    table = pd.DataFrame(rows)
    print("\n=== PR-AUC across the same folds ===")
    print(
        table[["xgboost", "lasso", "tree_depth2"]]
        .agg(["mean", "std", "min", "max"])
        .to_string(float_format=lambda v: f"{v:.4f}")
    )

    print("\n=== paired, fold by fold ===")
    for model in ("xgboost", "lasso"):
        diff = table[model] - table["tree_depth2"]
        wins = int((diff > 0).sum())
        print(
            f"  {model} - tree: mean {diff.mean():+.4f} +/- {diff.std():.4f}, "
            f"beats the tree on {wins}/{len(diff)} folds"
        )
    table.to_csv(f"reports/{config.dataset}/baseline_under_cv.csv", index=False)
    print(f"\nwritten to reports/{config.dataset}/baseline_under_cv.csv")


if __name__ == "__main__":
    main()
