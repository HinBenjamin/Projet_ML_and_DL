"""Why resistant isolates in unseen, mostly-susceptible lineages are missed.

unseen_lineage_test.py showed recall collapsing to 0.286 on held-out lineages
where resistance is rare, while ranking stayed far above chance. Two very
different causes produce that pattern, and they call for opposite responses:

  (a) The threshold is too high. The model ranks these isolates correctly but
      their probabilities sit below 0.673, so lowering it recovers them -- at
      some cost in specificity, which this script measures.

  (b) They carry a resistance mechanism the features barely capture. Sporadic
      resistance in a susceptible lineage is often plasmid-borne rather than a
      QRDR mutation. Then the model is right to be unsure, no threshold fixes
      it honestly, and the limitation belongs in the documentation instead.

So the script records every held-out isolate's probability, checks which of the
three top QRDR mutations each missed isolate actually carries, and sweeps the
threshold to price the trade-off.

Note the calibrator and threshold are already fitted on splits.val, which is
lineage-disjoint from train. "The model never saw an unseen lineage" is
therefore not the explanation; what val cannot represent is a lineage whose
resistance is sporadic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from amr.config import load_config
from amr.data.loader import load_splits
from amr.models import make_model

SEED = 42
FAMILY = "lasso"
N_LINEAGES = 20
THRESHOLD = 0.6726807558704376  # the deployed one
QRDR = ["SNP_gyrA_Ser83Leu", "SNP_gyrA_Asp87Asn", "SNP_parC_Ser80Ile"]
SPORADIC_MAX_PREVALENCE = 0.10


def main() -> None:
    config = load_config("configs/ciprofloxacin.yaml")
    splits = load_splits(config)
    X = pd.concat([splits.train.X, splits.val.X])
    y = np.concatenate([splits.train.y.to_numpy(), splits.val.y.to_numpy()])
    groups = np.concatenate([splits.train.groups.to_numpy(), splits.val.groups.to_numpy()])
    present = [c for c in QRDR if c in X.columns]
    if len(present) != len(QRDR):
        print(f"WARNING: missing from the feature set: {set(QRDR) - set(present)}")

    params = dict(getattr(config.models, FAMILY))
    sizes = pd.Series(groups).value_counts()

    records: list[pd.DataFrame] = []
    for lineage in sizes.head(N_LINEAGES).index:
        held = groups == lineage
        model = make_model(FAMILY, params, seed=SEED)
        model.fit(X[~held], y[~held])
        proba = model.predict_proba(X[held])[:, 1]
        # Vectorised: .iloc[i] on a 20929-column frame builds a Series per row.
        n_qrdr = X.loc[held, present].sum(axis=1).to_numpy()
        records.append(
            pd.DataFrame(
                {
                    "lineage": lineage,
                    "y": y[held].astype(int),
                    "proba": proba,
                    "n_qrdr": n_qrdr.astype(int),
                }
            )
        )
        print(f"  {lineage}: done", flush=True)

    isolates = pd.concat(records, ignore_index=True)
    prevalence = isolates.groupby("lineage")["y"].mean()
    isolates["sporadic"] = isolates["lineage"].map(prevalence) < SPORADIC_MAX_PREVALENCE
    isolates.to_csv("reports/unseen_lineage_isolates.csv", index=False)

    resistant = isolates[isolates["y"] == 1]
    missed = resistant[resistant["proba"] < THRESHOLD]
    caught = resistant[resistant["proba"] >= THRESHOLD]

    print("\n=== 1. Do the missed resistant isolates carry the QRDR mutations? ===")
    print(f"QRDR mutations counted: {present}")
    for label, group in (("caught", caught), ("missed", missed)):
        if group.empty:
            continue
        print(
            f"  {label} ({len(group)} isolates): "
            f"mean QRDR mutations {group['n_qrdr'].mean():.2f}, "
            f"carrying none: {int((group['n_qrdr'] == 0).sum())} "
            f"({(group['n_qrdr'] == 0).mean():.0%})"
        )
    sporadic_missed = missed[missed["sporadic"]]
    if not sporadic_missed.empty:
        print(
            f"  of the {len(sporadic_missed)} missed in sporadic-resistance lineages, "
            f"{int((sporadic_missed['n_qrdr'] == 0).sum())} carry no QRDR mutation at all"
        )

    print("\n=== 2. Probability of a resistant isolate, by lineage make-up ===")
    for label, group in (
        ("sporadic lineages (<10% R)", resistant[resistant["sporadic"]]),
        ("resistance common (>=10% R)", resistant[~resistant["sporadic"]]),
    ):
        if group.empty:
            continue
        print(
            f"  {label}: median {group['proba'].median():.3f}, "
            f"mean {group['proba'].mean():.3f}, "
            f"n={len(group)}"
        )

    print("\n=== 3. What a lower threshold would cost ===")
    susceptible = isolates[isolates["y"] == 0]
    sporadic_r = resistant[resistant["sporadic"]]
    rows = []
    for threshold in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, THRESHOLD, 0.8]:
        rows.append(
            {
                "threshold": threshold,
                "recall_sporadic": float((sporadic_r["proba"] >= threshold).mean()),
                "recall_all": float((resistant["proba"] >= threshold).mean()),
                "specificity": float((susceptible["proba"] < threshold).mean()),
                "false_alarms": int((susceptible["proba"] >= threshold).sum()),
            }
        )
    sweep = pd.DataFrame(rows)
    print(sweep.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n  susceptible isolates in the held-out lineages: {len(susceptible)}")
    print("\nwritten to reports/unseen_lineage_isolates.csv")


if __name__ == "__main__":
    main()
