from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def write_gwas_report(
    results: pd.DataFrame,
    out_dir: Path,
    top_n: int = 20,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sorted_results = results.sort_values("p_value", kind="mergesort").reset_index(drop=True)
    sorted_results.to_csv(out / "gwas_results.csv", index=False)

    m = max(len(sorted_results), 1)
    p = np.clip(sorted_results["p_value"].to_numpy(dtype=float), 1e-300, 1.0)
    neg_log_p = -np.log10(p)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(np.arange(len(sorted_results)), neg_log_p, s=8)
    ax.axhline(-np.log10(0.05 / m), color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Feature index (sorted by p-value)")
    ax.set_ylabel("-log10(p-value)")
    ax.set_title("GWAS association (training set)")
    fig.tight_layout()
    fig.savefig(out / "manhattan.png", dpi=150)
    plt.close(fig)

    top = sorted_results.head(top_n)
    lines = [
        "# GWAS top hits (training set)",
        "",
        "Associations are confounded by lineage (population structure); "
        "association is not causation. No mixed-model correction is applied; "
        "this report is an exploratory tool.",
        "",
        "Known QRDR genes (gyrA, gyrB, parC, parE) should be checked when "
        "interpreting the top hits.",
        "",
        "| feature | odds_ratio | p_value | q_value |",
        "|---|---|---|---|",
    ]
    for row in top.itertuples(index=False):
        lines.append(
            f"| {row.feature} | {row.odds_ratio:.4g} | {row.p_value:.4g} | {row.q_value:.4g} |"
        )
    (out / "top20.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
