"""Comment les souches s'organisent, et ce que cette organisation coûte.

Deux vues qui vont ensemble. L'ACP est la carte : sur des milliers de
variables de présence/absence, ses premiers axes dessinent la structure de
population — la parenté entre souches — et non la résistance. C'est attendu,
et c'est précisément le problème que le découpage par lignée existe pour
contenir : un modèle peut reconnaître un clone au lieu d'apprendre la
résistance.

La table est le diagnostic : pour chaque lignée, combien de souches, quelle
proportion résistante, et ce que le modèle y réussit. La carte montre la
structure, la table dit ce qu'elle coûte.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from amr.evaluation.subgroups import subgroup_metrics

# Colonnes qui décrivent l'isolat, pas son génome.
METADONNEES = ("sra", "Genome.Name", "y")

FOND = "#09090b"
PANNEAU = "#111113"
BORDURE = "#26262b"
TEXTE = "#e7e7ea"
TEXTE_DOUX = "#a1a1aa"
MARQUES = ("#16a34a", "#8b5cf6")


@dataclass(frozen=True)
class PCAResult:
    coordonnees: pd.DataFrame
    variance_expliquee: np.ndarray
    lignees: pd.Series


def _colonnes_de_variables(frame: pd.DataFrame, groups_column: str) -> list[str]:
    exclues = set(METADONNEES) | {groups_column}
    return [
        colonne
        for colonne in frame.columns
        if colonne not in exclues and pd.api.types.is_numeric_dtype(frame[colonne])
    ]


def acp_par_lignee(
    frame: pd.DataFrame,
    groups_column: str,
    n_components: int = 2,
    seed: int = 42,
) -> PCAResult:
    """Projette les souches sur leurs premiers axes principaux."""
    colonnes = _colonnes_de_variables(frame, groups_column)
    if not colonnes:
        raise ValueError("Aucune colonne numérique de variables à projeter")
    acp = PCA(n_components=n_components, random_state=seed)
    coordonnees = acp.fit_transform(frame[colonnes].to_numpy(dtype=float))
    return PCAResult(
        coordonnees=pd.DataFrame(
            coordonnees, columns=[f"axe_{i + 1}" for i in range(n_components)]
        ),
        variance_expliquee=acp.explained_variance_ratio_,
        lignees=frame[groups_column].reset_index(drop=True),
    )


def table_lignees(
    frame: pd.DataFrame,
    target: str,
    groups_column: str,
    proba: Sequence[float] | np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Prévalence de la résistance et performance du modèle, par lignée.

    Délègue tout le calcul à subgroup_metrics, qui écarte déjà les lignées trop
    petites ou trop déséquilibrées pour que leurs chiffres veuillent dire
    quelque chose.
    """
    brut = subgroup_metrics(
        frame[target].to_numpy(),
        proba,
        frame[groups_column],
        threshold=threshold,
    )
    return table_depuis_subgroups(brut)


def table_depuis_subgroups(brut: pd.DataFrame) -> pd.DataFrame:
    """La même table, depuis un artefact qui porte déjà ses sous-groupes.

    Candidate.subgroups est exactement la sortie de subgroup_metrics : la
    chaîne s'en sert plutôt que de refaire les prédictions.
    """
    if brut.empty:
        return pd.DataFrame(
            columns=["lignee", "n_isolats", "prevalence", "rappel", "specificite"]
        )
    return pd.DataFrame(
        {
            "lignee": brut["group"],
            "n_isolats": brut["n"],
            "prevalence": brut["n_positive"] / brut["n"],
            "rappel": brut["recall"],
            "specificite": brut["specificity"],
        }
    ).reset_index(drop=True)


def ecrire_figure_acp(resultat: PCAResult, chemin: Path) -> None:
    """Écrit la carte des souches, colorée par lignée, sur le fond sombre."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(7, 5), facecolor=FOND)
    axes.set_facecolor(PANNEAU)
    lignees = list(dict.fromkeys(resultat.lignees))
    for index, lignee in enumerate(lignees):
        masque = (resultat.lignees == lignee).to_numpy()
        axes.scatter(
            resultat.coordonnees.iloc[masque, 0],
            resultat.coordonnees.iloc[masque, 1],
            s=12,
            color=MARQUES[index % len(MARQUES)],
            alpha=0.75,
            linewidths=0,
            label=str(lignee) if index < 8 else None,
        )
    part = resultat.variance_expliquee
    axes.set_xlabel(f"axe 1 — {part[0]:.1%} de la variance", color=TEXTE_DOUX)
    axes.set_ylabel(f"axe 2 — {part[1]:.1%} de la variance", color=TEXTE_DOUX)
    axes.set_title(
        "Structure de population, pas résistance : les axes séparent les lignées",
        color=TEXTE,
        fontsize=10,
    )
    for bord in axes.spines.values():
        bord.set_color(BORDURE)
    axes.tick_params(colors=TEXTE_DOUX)
    if len(lignees) <= 8:
        legende = axes.legend(facecolor=PANNEAU, edgecolor=BORDURE, fontsize=8)
        for texte in legende.get_texts():
            texte.set_color(TEXTE_DOUX)
    figure.tight_layout()
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(chemin, dpi=140, facecolor=FOND)
    plt.close(figure)
