"""Does the 20929-feature pipeline beat a two-line rule?

Every benchmark here compared machine learning against other machine learning.
None compared it against the obvious baseline: count how many of the three
dominant QRDR mutations an isolate carries and threshold that.

The labels are laboratory antibiogram categories from the dataset's
phenotype_matrix, not genotype-derived, so this comparison is not circular.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from amr.benchmark.candidate import load_candidate
from amr.config import load_config
from amr.data.loader import load_splits

QRDR = ["SNP_gyrA_Ser83Leu", "SNP_gyrA_Asp87Asn", "SNP_parC_Ser80Ile"]


def scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = float(((pred == 1) & (y == 1)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    return {
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "missed": fn,
        "false_alarms": fp,
    }


def main() -> None:
    config = load_config("configs/ciprofloxacin.yaml")
    splits = load_splits(config)
    candidate = load_candidate(Path(config.paths.reports_dir) / "candidate.joblib")

    X, y = splits.test.X, splits.test.y.to_numpy()
    counts = X[QRDR].to_numpy().sum(axis=1)
    rules = {
        "Lasso (20929 features)": candidate.predict(X),
        "rule: >=1 QRDR mutation": (counts >= 1).astype(int),
        "rule: >=2 QRDR mutations": (counts >= 2).astype(int),
        "rule: all 3 QRDR mutations": (counts == 3).astype(int),
    }
    print(f"test split: {len(y)} isolates, {int(y.sum())} resistant\n")
    print(pd.DataFrame({k: scores(y, p) for k, p in rules.items()}).T.to_string())

    print("\n--- do the model and the >=2 rule decide the same way? ---")
    for name, part in (("train", splits.train), ("val", splits.val), ("test", splits.test)):
        Xp, yp = part.X, part.y.to_numpy()
        model_pred = candidate.predict(Xp)
        rule_pred = (Xp[QRDR].to_numpy().sum(axis=1) >= 2).astype(int)
        differ = model_pred != rule_pred
        n_same = len(yp) - int(differ.sum())
        line = f"  {name:6s} {n_same}/{len(yp)} identical"
        if differ.any():
            right_model = int((model_pred[differ] == yp[differ]).sum())
            line += (
                f"; of {int(differ.sum())} disagreements the model is right "
                f"{right_model}, the rule {int(differ.sum()) - right_model}"
            )
        print(line)


if __name__ == "__main__":
    main()
