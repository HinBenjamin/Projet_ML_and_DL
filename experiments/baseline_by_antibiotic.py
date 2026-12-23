"""Paired model-versus-baseline comparison, one antibiotic at a time.

The one-shot sweep in baseline_across_antibiotics.py could not support its own
ranking: on cefotaxime the fold-to-fold spread (0.408 +/- 0.221 PR-AUC) is
wider than the gaps it compared, and the verdict flipped when the split
changed. Pairing on identical folds cancels fold difficulty, which is what
makes the comparison readable.

This runs the comparison directly under grouped cross-validation on every
isolate tested for the drug, with no train/val/test split: the question is
whether learning beats three comparisons, not what the deployed model scores.
Groups are MLST lineages, so no lineage sits on both sides of a fold.

Usage: python experiments/baseline_by_antibiotic.py aztreonam cefuroxime
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from amr.models import make_model

SOURCE = "data/processed/ecoli_all_snp.parquet"
SPLIT_SUMMARY = "data/splits_all_snp_3way/split_summary.json"
SEEDS = (42, 43, 44)
N_SPLITS = 5
OUT = "reports/baseline_by_antibiotic.csv"


def feature_columns() -> list[str]:
    import pyarrow.parquet as pq

    drugs = set(json.load(open(SPLIT_SUMMARY))["drug_columns"])
    meta = {"souche", "lignee", "etude", "bloc"}
    return [n for n in pq.read_schema(SOURCE).names if n not in drugs | meta]


def merged(prior: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Earlier drugs are kept; only the ones recomputed in this run are replaced."""
    done = {r["drug"] for r in rows}
    kept = prior[~prior["drug"].isin(done)] if not prior.empty else prior
    return pd.concat([kept, pd.DataFrame(rows)], ignore_index=True)


def main() -> None:
    drugs = sys.argv[1:] or ["aztreonam"]
    features = feature_columns()
    # Fixed on purpose, not read from the config: the config now holds a search
    # grid, and the first six antibiotics were measured at C=0.05. Following
    # the config would make the later drugs incomparable with them.
    lasso_params = {"C": 0.05, "max_iter": 5000}
    # Keep earlier drugs: the run is long enough that nobody should have to
    # redo it to add one. Drugs named again are recomputed, not duplicated.
    prior = pd.read_csv(OUT) if Path(OUT).is_file() else pd.DataFrame()
    rows = []

    for drug in drugs:
        started = time.time()
        df = pd.read_parquet(SOURCE, columns=["lignee", drug, *features])
        df = df[df[drug].isin([0, 1])].reset_index(drop=True)
        y = df[drug].to_numpy().astype(int)
        groups = df["lignee"].astype(str).to_numpy()
        X = df[features]
        print(
            f"\n=== {drug}: {len(y)} isolates, {int(y.sum())} resistant "
            f"({y.mean():.1%}), {len(set(groups))} lineages ===",
            flush=True,
        )
        if y.sum() < 30 or len(y) - y.sum() < 30:
            print("  too few of one class, skipped")
            continue

        for seed in SEEDS:
            splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(splitter.split(X, y, groups)):
                if len(np.unique(y[te])) < 2:
                    continue
                scores = {}
                for name, model in (
                    ("xgboost", make_model("xgboost", {}, seed=seed)),
                    ("lasso", make_model("lasso", lasso_params, seed=seed)),
                    ("tree_depth2", DecisionTreeClassifier(max_depth=2, random_state=seed)),
                ):
                    model.fit(X.iloc[tr], y[tr])
                    scores[name] = float(
                        average_precision_score(y[te], model.predict_proba(X.iloc[te])[:, 1])
                    )
                rows.append({"drug": drug, "seed": seed, "fold": fold, **scores})
                print(
                    f"  seed {seed} fold {fold}: "
                    + " ".join(f"{k}={v:.3f}" for k, v in scores.items()),
                    flush=True,
                )
        print(f"  {drug} done in {time.time() - started:.0f} s", flush=True)
        merged(prior, rows).to_csv(OUT, index=False)  # checkpoint after each drug

    table = merged(prior, rows)
    if table.empty:
        print("nothing scored")
        return
    print("\n=== paired against the depth-2 tree ===")
    for drug, group in table.groupby("drug"):
        for model in ("xgboost", "lasso"):
            diff = group[model] - group["tree_depth2"]
            print(
                f"  {drug:14s} {model:8s} {diff.mean():+.4f} +/- {diff.std():.4f}  "
                f"wins {int((diff > 0).sum())}/{len(diff)}  "
                f"(tree {group['tree_depth2'].mean():.3f}, model {group[model].mean():.3f})"
            )
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
