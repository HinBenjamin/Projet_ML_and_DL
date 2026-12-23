"""Streamlit studio: read-only view of what the pipeline already produced.

Everything here is loaded from artifacts on disk or from the MLflow registry.
The page computes no metric of its own, so it cannot disagree with the
benchmark -- if a number looks wrong, the artifact is wrong. The one thing it
does compute is the prediction for an isolate the user builds by hand, which it
gets from the served model itself.

Run with: amr dashboard
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from amr.benchmark.candidate import Candidate, load_candidate
from amr.config import AppConfig, load_config
from amr.explain.shap_explainer import UnsupportedExplainerError, explain_local
from amr.serving.bundle import ProductionBundle, load_production_bundle

# Overridable so the same app can be shipped as a demo (Hugging Face Space)
# for another antibiotic without editing the code.
CONFIG_PATH = os.environ.get("AMR_CONFIG", "configs/ciprofloxacin.yaml")
# shortcut: the builder only offers the 50 strongest features, because a
# multiselect holding all 20 929 is unusable in a browser. Raise it the day
# someone needs a specific weak gene.
TOP_TOGGLES = 50


@st.cache_resource
def _candidate(path: str) -> Candidate:
    return load_candidate(Path(path))


@st.cache_resource
def _served(config_path: str) -> ProductionBundle | None:
    """The model actually carrying the production alias, or None."""
    try:
        return load_production_bundle(load_config(config_path))
    except Exception:  # no registry, or nothing promoted yet
        return None


def _alias_version(config: AppConfig, alias: str) -> int | None:
    try:
        from mlflow.tracking import MlflowClient

        version = MlflowClient().get_model_version_by_alias(config.registry.model_name, alias)
        return int(version.version)
    except Exception:
        return None


# The palette of slides/custom.scss, so the demo and the presentation read as
# one project. Cosmetic only: Streamlit's data-testid selectors can change
# between versions, and the page stays usable if they do.
# shortcut: copied values rather than parsed from the .scss; sync by hand if the
# slides change their accent colour.
STYLE = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Silkscreen&family=JetBrains+Mono:wght@400;700&display=swap');

  html, body, [class*="css"] { font-family: "JetBrains Mono", ui-monospace, monospace; }
  h1, h2, h3 { font-family: "Silkscreen", monospace; letter-spacing: 0; line-height: 1.5; }
  h1 { color: #e7e7ea; font-size: 1.5rem; }
  h2 {
    color: #e7e7ea; font-size: 1.05rem;
    border-bottom: 1px solid #26262b; padding-bottom: 0.4em;
  }
  h3 { color: #4ade80; font-size: 0.8rem; }
  [data-testid="stMetric"] {
    background: #111113; border: 1px solid #26262b;
    border-radius: 0; padding: 0.8rem 1rem;
  }
  [data-testid="stMetricValue"] {
    font-family: "Silkscreen", monospace; color: #4ade80; font-weight: 400;
    font-size: 1.25rem;
    /* Silkscreen est large : sans cela un libellé comme « SENSIBLE » est tronqué. */
    white-space: normal; overflow: visible; text-overflow: clip; overflow-wrap: anywhere;
  }
  [data-testid="stMetricValue"] > div {
    white-space: normal; overflow: visible; text-overflow: clip;
  }
  [data-testid="stMetricLabel"] { color: #a1a1aa; }
  [data-testid="stCaptionContainer"] { color: #71717a; }
  [data-testid="stDataFrame"] { border: 1px solid #26262b; }
  .stTabs [aria-selected="true"] { color: #4ade80; }
  .stAlert { border-radius: 0; border-left: 2px solid #fb923c; }
  .stButton button, .stDownloadButton button { border-radius: 0; border: 1px solid #26262b; }
  code { color: #4ade80; }
</style>
"""

AXES = {
    "index": ["Réel sensible", "Réel résistant"],
    "columns": ["Prédit sensible", "Prédit résistant"],
}


def _matrix(tp: int, fn: int, fp: int, tn: int) -> pd.DataFrame:
    return pd.DataFrame([[tn, fp], [fn, tp]], index=AXES["index"], columns=AXES["columns"])


def _matrix_from_counts(metrics: dict[str, float]) -> pd.DataFrame | None:
    """The matrix the run recorded, or None for an artifact predating the counts."""
    if not {"tp", "fn", "fp", "tn"} <= set(metrics):
        return None
    return _matrix(*(int(round(metrics[key])) for key in ("tp", "fn", "fp", "tn")))


def _matrix_from_rates(n: int, n_positive: int, recall: float, specificity: float) -> pd.DataFrame:
    """Rebuild the matrix from rates and class sizes.

    Exact: recall and specificity are ratios of integers over n_positive and
    n - n_positive, so rounding recovers the counts the metrics came from.
    """
    n_negative = n - n_positive
    tp = int(round(recall * n_positive))
    tn = int(round(specificity * n_negative))
    return _matrix(tp, n_positive - tp, n_negative - tn, tn)


def _show_matrix(frame: pd.DataFrame) -> None:
    st.dataframe(frame.style.background_gradient(cmap="BuGn", axis=None), width="content")


def _empty_isolate(candidate: Candidate) -> pd.DataFrame:
    return pd.DataFrame(0, index=[0], columns=candidate.feature_schema, dtype="uint8")


def _studio(candidate: Candidate) -> None:
    """Build an isolate by hand and read what the served model makes of it."""
    shap_global = candidate.shap_global
    if shap_global.empty:
        st.info("Pas de classement SHAP dans cet artefact : rien à proposer à cocher.")
        return

    st.caption(
        "Isolat fictif : toutes les variables sont absentes sauf celles cochées. "
        "Un vrai génome porte des milliers de gènes, donc la probabilité "
        "ci-dessous illustre le modèle servi, elle ne remplace pas une "
        "prédiction sur un génome complet (`POST /predict`)."
    )
    controls, results = st.columns([2, 3], gap="large")

    with controls:
        chosen = st.multiselect(
            "Mutations / gènes présents",
            [str(name) for name in shap_global["feature"].head(TOP_TOGGLES)],
            help="Classées par importance SHAP. Tape pour chercher.",
        )

    row = _empty_isolate(candidate)
    row.loc[0, chosen] = 1
    probability = float(candidate.predict_proba(row)[0])
    reference = float(candidate.predict_proba(_empty_isolate(candidate))[0])

    with results:
        verdict = st.columns(3)
        verdict[0].metric(
            "Probabilité de résistance",
            f"{probability:.3f}",
            delta=f"{probability - reference:+.3f}" if chosen else None,
            help=f"Isolat sans aucune variable : {reference:.3f}",
        )
        verdict[1].metric("Seuil", f"{candidate.threshold:.3f}")
        verdict[2].metric(
            "Décision", "résistant" if probability >= candidate.threshold else "sensible"
        )
        st.progress(min(probability, 1.0))

        if not chosen:
            st.info("Coche une mutation pour voir ce qu'elle change.")
            return
        try:
            local = explain_local(
                candidate.model, row, _empty_isolate(candidate), top_k=len(chosen) or 1
            )
        except (UnsupportedExplainerError, ValueError) as exc:
            # A MLP has no explainer; the probability above still stands.
            st.caption(f"Pas de décomposition SHAP pour ce modèle : {exc}")
            return
        st.caption(
            "Contribution de chaque variable cochée, mesurée contre un isolat "
            "sans aucune variable. En log-odds : positif pousse vers "
            "« résistant »."
        )
        st.dataframe(
            local[["feature", "shap"]],
            width="stretch",
            hide_index=True,
            column_config={
                "feature": st.column_config.TextColumn("Mutation / gène"),
                "shap": st.column_config.NumberColumn("Contribution (log-odds)", format="%.3f"),
            },
        )


def _performance(candidate: Candidate, config: AppConfig) -> None:
    metrics = candidate.test_metrics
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

    st.subheader("Matrice de confusion")
    st.caption(f"Au seuil servi ({candidate.threshold:.3f}), sur le jeu de test.")
    matrix = _matrix_from_counts(metrics)
    if matrix is None:
        st.info(
            "Cet artefact ne porte pas les effectifs (il est antérieur à leur "
            "enregistrement). Relance `amr benchmark` pour la matrice globale ; "
            "celles par lignée ci-dessous se reconstruisent, elles."
        )
    else:
        _show_matrix(matrix)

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
        lineages = st.columns(min(len(subgroups), 3))
        for col, row in zip(lineages, subgroups.itertuples(index=False), strict=False):
            with col:
                st.caption(f"**{row.group}** — {row.n} isolats, {row.n_positive} résistants")
                _show_matrix(
                    _matrix_from_counts(row._asdict())
                    or _matrix_from_rates(
                        int(row.n), int(row.n_positive), row.recall, row.specificity
                    )
                )

    unseen = Path(config.paths.reports_dir) / "unseen_lineage_test.csv"
    if unseen.is_file():
        st.subheader("Lignées jamais vues à l'entraînement")
        st.caption(
            "Épreuve plus dure que la validation croisée groupée : la lignée "
            "testée n'a aucun parent dans l'entraînement. "
            "experiments/unseen_lineage_test.py"
        )
        st.dataframe(pd.read_csv(unseen), width="stretch")

    st.header("Comparaison des familles de modèles")
    summary = Path(config.paths.reports_dir) / "benchmark_summary.csv"
    if summary.is_file():
        st.dataframe(pd.read_csv(summary), width="stretch")
        st.caption(
            "Moyennes de validation croisée groupée sur le jeu d'entraînement "
            "seul. Le choix du gagnant n'a jamais vu le jeu de test. "
            "⚠️ Ce tableau vient du dernier benchmark lancé, qui peut être "
            "postérieur à la version servie en tête de page. La ligne "
            "`baseline_tree` est une référence volontairement bête : si un "
            "modèle ne la dépasse pas, il n'apporte rien."
        )


def _global_shap(candidate: Candidate) -> None:
    st.header("Mutations qui portent la décision")
    shap_global = candidate.shap_global
    if shap_global.empty:
        st.info("Pas d'explication SHAP dans cet artefact.")
        return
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


def _monitoring(config: AppConfig) -> None:
    st.header("Dérive des données")
    drift_path = Path(config.paths.reports_dir) / "drift" / "report.json"
    if not drift_path.is_file():
        st.info("Aucun rapport de dérive. Lance `amr drift-report`.")
        return
    report = json.loads(drift_path.read_text(encoding="utf-8"))
    drift_cols = st.columns(4)
    drift_cols[0].metric("Prédictions lues", report["n_records"])
    drift_cols[1].metric("Exploitables", report["n_usable"])
    drift_cols[2].metric("Alerte", "oui" if report["alert"] else "non")
    drift_cols[3].metric("p (test KS)", f"{report['score_p_value']:.2e}")
    features = pd.DataFrame(report["features"])
    if not features.empty:
        st.dataframe(features.sort_values("psi", ascending=False), width="stretch")


def main() -> None:
    st.set_page_config(page_title="Résistance ciprofloxacine", layout="wide")
    config = load_config(CONFIG_PATH)
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("Résistance à la ciprofloxacine — *E. coli*")

    # Show what is served, not the last thing trained: a finished benchmark
    # overwrites candidate.joblib while production still points at an older
    # version, and reading the file would label staging numbers as production.
    bundle = _served(CONFIG_PATH)
    if bundle is not None:
        candidate = bundle.candidate
        shown = f"v{bundle.version}"
    else:
        candidate_path = Path(config.paths.reports_dir) / "candidate.joblib"
        if not candidate_path.is_file():
            st.error("Aucun modèle promu ni entraîné. Lance `amr benchmark`.")
            return
        candidate = _candidate(str(candidate_path))
        shown = "aucune"
        st.warning(
            "Aucun modèle n'est promu en production. Les chiffres ci-dessous "
            f"viennent du dernier entraînement ({candidate_path}), qui n'est "
            "pas servi."
        )

    head = st.columns(4)
    head[0].metric("Modèle", candidate.family)
    head[1].metric("Calibration", candidate.calibration_method)
    head[2].metric("Seuil de décision", f"{candidate.threshold:.4f}")
    head[3].metric("Version servie", shown)

    staging = _alias_version(config, "staging")
    if bundle is not None and staging is not None and staging != bundle.version:
        st.info(
            f"Une version {staging} attend en staging, la production sert la "
            f"version {bundle.version}. Cette page décrit la version servie."
        )
    st.caption(
        "Le seuil maximise le F1 sur la validation. Ce n'est pas un arbitrage "
        "clinique : le coût d'un résistant manqué et celui d'un sensible "
        "sur-traité n'y sont pas pris en compte."
    )

    studio, performance, explications, suivi = st.tabs(
        ["🧪 Studio", "📊 Performance", "🔍 Explications", "📡 Suivi"]
    )
    with studio:
        _studio(candidate)
    with performance:
        _performance(candidate, config)
    with explications:
        _global_shap(candidate)
    with suivi:
        _monitoring(config)

    st.divider()
    st.caption(
        "Ce tableau de bord décrit le modèle servi. Pour la présentation du "
        "projet — ce que fait l'outil, ses limites, sa méthode — voir "
        "[la page du projet](https://hinbenjamin.github.io/Projet_ML_and_DL/)."
    )


if __name__ == "__main__":
    main()
