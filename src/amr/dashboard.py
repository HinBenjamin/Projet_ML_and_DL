"""Streamlit dashboard: read-only view of what the pipeline already produced.

Everything here is loaded from artifacts on disk or from the MLflow registry.
The dashboard computes no metric of its own, so it cannot disagree with the
benchmark -- if a number looks wrong, the artifact is wrong.

Run with: amr dashboard
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from amr.benchmark.candidate import Candidate, load_candidate
from amr.config import AppConfig, load_config

CONFIG_PATH = "configs/ciprofloxacin.yaml"


@st.cache_resource
def _candidate(path: str) -> Candidate:
    return load_candidate(Path(path))


def _production_version(config: AppConfig) -> tuple[int, str] | None:
    """Ask the registry which version carries the production alias."""
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        version = client.get_model_version_by_alias(
            config.registry.model_name, "production"
        )
        return int(version.version), str(version.run_id)
    except Exception:  # registry absent or no alias set; the page still works
        return None


def main() -> None:
    st.set_page_config(page_title="Résistance ciprofloxacine", layout="wide")
    config = load_config(CONFIG_PATH)
    st.title("Résistance à la ciprofloxacine — *E. coli*")

    candidate_path = Path(config.paths.reports_dir) / "candidate.joblib"
    if not candidate_path.is_file():
        st.error(f"Aucun candidat entraîné ({candidate_path}). Lance `amr benchmark`.")
        return
    candidate = _candidate(str(candidate_path))
    metrics = candidate.test_metrics

    promoted = _production_version(config)
    head = st.columns(4)
    head[0].metric("Modèle", candidate.family)
    head[1].metric("Calibration", candidate.calibration_method)
    head[2].metric("Seuil de décision", f"{candidate.threshold:.4f}")
    head[3].metric(
        "En production",
        f"v{promoted[0]}" if promoted else "aucune",
    )
    st.caption(
        "Le seuil maximise le F1 sur la validation. Ce n'est pas un arbitrage "
        "clinique : le coût d'un résistant manqué et celui d'un sensible "
        "sur-traité n'y sont pas pris en compte."
    )

    st.header("Performance sur le jeu de test")
    st.caption(
        "Jeu jamais utilisé pour choisir le modèle, le seuil ou le calibrateur. "
        "Lu une seule fois, à la fin."
    )
    cols = st.columns(5)
    for col, (label, key) in zip(
        cols,
        [
            ("PR-AUC", "pr_auc"),
            ("ROC-AUC", "roc_auc"),
            ("Sensibilité", "recall"),
            ("Spécificité", "specificity"),
            ("Brier", "brier"),
        ],
        strict=False,
    ):
        if key in metrics:
            low, high = candidate.test_ci.get(key, (float("nan"),) * 2)
            col.metric(label, f"{metrics[key]:.4f}")
            if low == low:  # not NaN
                col.caption(f"IC 95 % [{low:.3f}, {high:.3f}]")

    st.header("Par lignée")
    subgroups = candidate.subgroups
    if subgroups.empty:
        st.info("Aucune lignée du jeu de test n'atteint le minimum par classe.")
    else:
        st.caption(
            "Seules les lignées ayant assez d'isolats de chaque classe sont "
            "affichées : sur une lignée à un seul résistant, les chiffres "
            "paraissent catastrophiques sans rien vouloir dire."
        )
        st.dataframe(subgroups, width="stretch")

    unseen = Path(config.paths.reports_dir) / "unseen_lineage_test.csv"
    if unseen.is_file():
        st.subheader("Lignées jamais vues à l'entraînement")
        st.caption(
            "Épreuve plus dure que la validation croisée groupée : la lignée "
            "testée n'a aucun parent dans l'entraînement. "
            "experiments/unseen_lineage_test.py"
        )
        st.dataframe(pd.read_csv(unseen), width="stretch")

    st.header("Mutations qui portent la décision")
    shap_global = candidate.shap_global
    if shap_global.empty:
        st.info("Pas d'explication SHAP dans cet artefact.")
    else:
        # st.bar_chart sorts its index alphabetically, which destroys the
        # ranking; a progress column keeps the rows in the order given.
        top = shap_global.head(20)
        st.dataframe(
            top,
            width="stretch",
            hide_index=True,
            column_config={
                "feature": st.column_config.TextColumn("Mutation / gène"),
                "mean_abs_shap": st.column_config.ProgressColumn(
                    "Importance (|SHAP| moyen)",
                    min_value=0.0,
                    max_value=float(top["mean_abs_shap"].max()),
                    format="%.3f",
                ),
            },
        )
        st.caption(
            "Importance mesurée sur ce jeu de données. Ce classement ne "
            "démontre pas que ces mutations causent la résistance : il dit sur "
            "quoi le modèle s'appuie."
        )

    st.header("Dérive des données")
    drift_path = Path(config.paths.reports_dir) / "drift" / "report.json"
    if not drift_path.is_file():
        st.info("Aucun rapport de dérive. Lance `amr drift-report`.")
    else:
        report = json.loads(drift_path.read_text(encoding="utf-8"))
        drift_cols = st.columns(4)
        drift_cols[0].metric("Prédictions lues", report["n_records"])
        drift_cols[1].metric("Exploitables", report["n_usable"])
        drift_cols[2].metric("Alerte", "oui" if report["alert"] else "non")
        drift_cols[3].metric("p (test KS)", f"{report['score_p_value']:.2e}")
        features = pd.DataFrame(report["features"])
        if not features.empty:
            st.dataframe(
                features.sort_values("psi", ascending=False), width="stretch"
            )

    st.header("Comparaison des familles de modèles")
    summary = Path(config.paths.reports_dir) / "benchmark_summary.csv"
    if summary.is_file():
        st.dataframe(pd.read_csv(summary), width="stretch")
        st.caption(
            "Moyennes de validation croisée groupée sur le jeu d'entraînement "
            "seul. Le choix du gagnant n'a jamais vu le jeu de test."
        )


if __name__ == "__main__":
    main()
