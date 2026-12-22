"""Does machine learning earn its keep, antibiotic by antibiotic?

For ciprofloxacin a two-line rule on three QRDR mutations reproduces the whole
pipeline (see qrdr_baseline.py). That may be a property of ciprofloxacin, not
of the method: resistance to other drugs may be spread over many weak signals
that no small rule can capture.

The baseline here is deliberately domain-free, so it is fair to every drug: a
decision tree of depth 2 (at most three comparisons) and of depth 1 (a single
feature). Whatever the biology, if a depth-2 tree matches the full model then
the extra 34,742 features bought nothing.

Splits are the project's lineage-grouped 3-way splits: no lineage appears on
both sides (split_summary.json, group_integrity).
"""

from __future__ import annotations

import warnings

import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from amr.config import load_config
from amr.models import make_model

SPLITS_DIR = "data/splits_all_snp_3way"
MIN_TRAIN = 300
MIN_TEST = 100
MIN_PREVALENCE = 0.08
SEED = 42


def _labels(series: pd.Series) -> pd.Series:
    """Float, not int: untested isolates stay NA and are dropped per drug."""
    if series.dtype == object:
        return series.map({"Resistant": 1.0, "Susceptible": 0.0})
    return series.astype("float64")


def main() -> None:
    config = load_config("configs/ciprofloxacin.yaml")
    lasso_params = dict(config.models.lasso)

    X_train = pd.read_parquet(f"{SPLITS_DIR}/X_train.parquet")
    X_test = pd.read_parquet(f"{SPLITS_DIR}/X_test.parquet")
    Y_train = pd.read_parquet(f"{SPLITS_DIR}/Y_train.parquet")
    Y_test = pd.read_parquet(f"{SPLITS_DIR}/Y_test.parquet")

    rows = []
    for drug in Y_train.columns:
        y_tr_all, y_te_all = _labels(Y_train[drug]), _labels(Y_test[drug])
        tr, te = y_tr_all.notna(), y_te_all.notna()
        if tr.sum() < MIN_TRAIN or te.sum() < MIN_TEST:
            continue
        y_tr = y_tr_all[tr].to_numpy().astype(int)
        y_te = y_te_all[te].to_numpy().astype(int)
        prevalence = y_tr.mean()
        if not MIN_PREVALENCE <= prevalence <= 1 - MIN_PREVALENCE:
            continue
        Xtr, Xte = X_train[tr.to_numpy()], X_test[te.to_numpy()]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lasso = make_model("lasso", lasso_params, seed=SEED).fit(Xtr, y_tr)
        p_lasso = lasso.predict(Xte)
        trees = {
            depth: DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(Xtr, y_tr)
            for depth in (1, 2)
        }
        f1_lasso = f1_score(y_te, p_lasso, zero_division=0)
        f1_d2 = f1_score(y_te, trees[2].predict(Xte), zero_division=0)
        rows.append(
            {
                "antibiotic": drug,
                "n_train": int(tr.sum()),
                "prev": float(prevalence),
                "f1_depth1": f1_score(y_te, trees[1].predict(Xte), zero_division=0),
                "f1_depth2": f1_d2,
                "f1_lasso": f1_lasso,
                "gain": f1_lasso - f1_d2,
                "recall_lasso": recall_score(y_te, p_lasso, zero_division=0),
            }
        )
        print(f"  {drug}: done", flush=True)

    table = pd.DataFrame(rows).sort_values("gain")
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(
        "\ngain = F1(full Lasso) - F1(depth-2 tree). Near zero means the extra "
        f"{X_train.shape[1] - 3} features bought nothing."
    )
    strong = table[table["gain"] >= 0.05]
    print(f"\ndrugs where the model clearly beats three comparisons: {len(strong)} of {len(table)}")
    if not strong.empty:
        print("  " + ", ".join(f"{r.antibiotic} (+{r.gain:.3f})" for r in strong.itertuples()))
    table.to_csv("reports/baseline_across_antibiotics.csv", index=False)
    print("\nwritten to reports/baseline_across_antibiotics.csv")


if __name__ == "__main__":
    main()
