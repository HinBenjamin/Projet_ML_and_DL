"""Comment les souches s'organisent, et ce que cette organisation coûte.

Deux vues qui vont ensemble. L'ACP est la carte : elle projette les
souches sur leurs premiers axes principaux et les colore par lignée. Ce que
ces axes séparent se lit sur la carte ; le code ne l'affirme pas, faute de
l'avoir mesuré. C'est le découpage par lignée qui contient le risque qu'un
modèle reconnaisse un clone au lieu d'apprendre la résistance.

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

# Colonnes qui décrivent l'isolat, pas son génome. La cible s'y ajoute :
# une config avec « target: resistant » ferait sinon entrer l'étiquette
# dans l'ACP comme une variable génomique.
METADONNEES = ("sra", "Genome.Name")

FOND = "#09090b"
PANNEAU = "#111113"
BORDURE = "#26262b"
TEXTE = "#e7e7ea"
TEXTE_DOUX = "#a1a1aa"
# Deux teintes validees sur le fond sombre, plus un gris pour le reste.
MARQUES = ("#16a34a", "#8b5cf6")
GRIS = "#52525b"


@dataclass(frozen=True)
class PCAResult:
    coordonnees: pd.DataFrame
    variance_expliquee: np.ndarray
    lignees: pd.Series


def _colonnes_de_variables(
    frame: pd.DataFrame, groups_column: str, target: str = "y"
) -> list[str]:
    exclues = set(METADONNEES) | {groups_column, target}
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
    target: str = "y",
) -> PCAResult:
    """Projette les souches sur leurs premiers axes principaux."""
    colonnes = _colonnes_de_variables(frame, groups_column, target=target)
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


def groupes_a_colorier(
    lignees: pd.Series, maximum: int = len(MARQUES)
) -> list[tuple[str, str]]:
    """Les plus grosses lignées, nommées ; tout le reste groupé en gris.

    Faire tourner deux teintes sur 520 lignées n'encode rien : deux souches
    de la même couleur n'ont alors rien en commun. Mieux vaut nommer celles
    qu'on peut distinguer et dire que le reste est le reste.
    """
    effectifs = lignees.value_counts()
    nommees = list(effectifs.index[:maximum])
    groupes = [(str(nom), MARQUES[i]) for i, nom in enumerate(nommees)]
    if len(effectifs) > len(nommees):
        groupes.append(("autres", GRIS))
    return groupes


def _pourcent(part: float) -> str:
    """12,4 % — virgule décimale et espace insécable, comme le reste de la fiche."""
    return f"{part * 100:.1f}".replace(".", ",") + "\u202f%"


def titre_figure(resultat: PCAResult) -> str:
    """Ce que la figure montre, en chiffres, sans rien conclure."""
    part = resultat.variance_expliquee
    n_lignees = resultat.lignees.nunique()
    souches = f"{len(resultat.coordonnees):,}".replace(",", "\u202f")
    return (
        f"{souches} souches, {n_lignees} lignées — "
        f"axes 1 et 2, {_pourcent(part[0] + part[1])} de la variance"
    )


def ecrire_figure_acp(resultat: PCAResult, chemin: Path) -> None:
    """Écrit la carte des souches sur le fond sombre de la vitrine."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "monospace"
    plt.rcParams["font.monospace"] = ["DejaVu Sans Mono"]

    figure, axes = plt.subplots(figsize=(7, 5), facecolor=FOND)
    axes.set_facecolor(PANNEAU)
    groupes = groupes_a_colorier(resultat.lignees)
    nommees = {nom for nom, _ in groupes if nom != "autres"}
    for nom, couleur in groupes:
        masque = (
            resultat.lignees.isin(nommees) == False  # noqa: E712
            if nom == "autres"
            else (resultat.lignees.astype(str) == nom)
        ).to_numpy()
        axes.scatter(
            resultat.coordonnees.iloc[masque, 0],
            resultat.coordonnees.iloc[masque, 1],
            s=12,
            color=couleur,
            alpha=0.45 if nom == "autres" else 0.85,
            linewidths=0,
            label=nom,
            zorder=1 if nom == "autres" else 2,
        )
    part = resultat.variance_expliquee
    axes.set_xlabel(f"axe 1 — {_pourcent(part[0])} de la variance", color=TEXTE_DOUX)
    axes.set_ylabel(f"axe 2 — {_pourcent(part[1])} de la variance", color=TEXTE_DOUX)
    axes.set_title(titre_figure(resultat), color=TEXTE, fontsize=10)
    for bord in axes.spines.values():
        bord.set_color(BORDURE)
    axes.tick_params(colors=TEXTE_DOUX)
    legende = axes.legend(facecolor=PANNEAU, edgecolor=BORDURE, fontsize=8)
    for texte in legende.get_texts():
        texte.set_color(TEXTE_DOUX)
    figure.tight_layout()
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(chemin, dpi=140, facecolor=FOND)
    plt.close(figure)
