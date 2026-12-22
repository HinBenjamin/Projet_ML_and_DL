"""Hold out one whole lineage, train on all the others, predict the unseen one.

Harsher than the grouped cross-validation the pipeline uses: there, every fold
still contains a quarter of the lineages, so a held-out lineage usually has
close relatives in the training set. Here it has none.

This is the question Yu, Wheeler & Barquist (PLoS Biol 23(12): e3003539, 2025)
raise for mechanistic claims: a model leaning on lineage markers "will fail on
strains from previously unseen lineages". It is an approximation of their test,
not a replication -- they cut clades from a phylogenetic tree at deep
divergences, and this dataset carries only MLST groups.

Single-class lineages get recall or specificity, never PR-AUC: a lineage with no
resistant isolate has no precision-recall curve to speak of.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from amr.config import load_config
from amr.data.loader import load_splits
from amr.models import make_model

SEED = 42
FAMILY = "lasso"
N_LINEAGES = 20  # the largest ones; the tail is too small to score


def summarise(table: pd.DataFrame) -> None:
    """Report recall split by how resistant the held-out lineage itself is.

    A bare PR-AUC mean across lineages is misleading: PR-AUC's baseline is the
    lineage's own prevalence, which ranges here from 0.5% to 100%. Lift (PR-AUC
    over prevalence) separates ranking quality from that baseline, and recall at
    the deployed threshold is what a lab would actually experience.
    """
    scored = table.dropna(subset=["pr_auc"]).copy()
    scored["lift"] = scored["pr_auc"] / scored["prevalence"]
    print("\n--- ranking quality, relative to each lineage's own baseline ---")
    print(
        scored[["lineage", "n", "n_resistant", "prevalence", "pr_auc", "lift"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"
        )
    )
    print("  (lift 1.0 = no better than chance for that lineage)")

    positive = table[table["n_resistant"] > 0]
    print("\n--- recall at the deployed threshold, by lineage make-up ---")
    for label, group in (
        ("mostly susceptible (<10% R)", positive[positive["prevalence"] < 0.10]),
        ("resistance common (>=10% R)", positive[positive["prevalence"] >= 0.10]),
    ):
        if group.empty:
            continue
        caught = float((group["recall"] * group["n_resistant"]).round().sum())
        total = float(group["n_resistant"].sum())
        print(f"  {label}: {caught:.0f}/{total:.0f} detected -> recall {caught / total:.3f}")
    caught_all = float((positive["recall"] * positive["n_resistant"]).round().sum())
    total_all = float(positive["n_resistant"].sum())
    print(
        f"  all held-out lineages: {caught_all:.0f}/{total_all:.0f} -> {caught_all / total_all:.3f}"
    )
    print(
        f"  specificity stays high: median {table['specificity'].median():.3f}, "
        f"min {table['specificity'].min():.3f}"
    )


def main() -> None:
    config = load_config("configs/ciprofloxacin.yaml")
    splits = load_splits(config)
    X = pd.concat([splits.train.X, splits.val.X])
    y = np.concatenate([splits.train.y.to_numpy(), splits.val.y.to_numpy()])
    groups = np.concatenate([splits.train.groups.to_numpy(), splits.val.groups.to_numpy()])
    print(f"train+val: {len(y)} isolates, {int(y.sum())} resistant")
    print(f"lineages: {len(set(groups))}, holding out the {N_LINEAGES} largest\n")

    sizes = pd.Series(groups).value_counts()
    params = dict(getattr(config.models, FAMILY))
    threshold = 0.6726807558704376  # the deployed threshold, for recall/specificity

    rows = []
    for lineage in sizes.head(N_LINEAGES).index:
        held = groups == lineage
        y_held = y[held]
        n_pos = int(y_held.sum())
        n_neg = len(y_held) - n_pos

        model = make_model(FAMILY, params, seed=SEED)
        model.fit(X[~held], y[~held])
        proba = model.predict_proba(X[held])[:, 1]
        predicted = proba >= threshold

        rows.append(
            {
                "lineage": lineage,
                "n": len(y_held),
                "n_resistant": n_pos,
                "pr_auc": (
                    float(average_precision_score(y_held, proba)) if n_pos and n_neg else np.nan
                ),
                "recall": float(predicted[y_held == 1].mean()) if n_pos else np.nan,
                "specificity": (float((~predicted[y_held == 0]).mean()) if n_neg else np.nan),
            }
        )
        print(f"  {lineage}: done ({len(y_held)} isolates)", flush=True)

    table = pd.DataFrame(rows).sort_values("n", ascending=False)
    table["prevalence"] = table["n_resistant"] / table["n"]
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    summarise(table)
    table.to_csv("reports/unseen_lineage_test.csv", index=False)
    print("\nwritten to reports/unseen_lineage_test.csv")


if __name__ == "__main__":
    main()
