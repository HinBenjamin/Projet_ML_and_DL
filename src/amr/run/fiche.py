"""La fiche de suivi d'une exécution.

Une page qui dit ce qui a tourné, ce qui en est sorti, et ce qui a été refusé.
Elle ne produit aucune affirmation sur la biologie : la seule prose libre est
la note écrite à la main, recopiée telle quelle.

Deux règles qu'elle applique sans condition. Le modèle est toujours montré à
côté de l'arbre de décision de profondeur 2 : se comparer au hasard flatte.
Et un refus de la barrière produit une fiche normale portant son verdict, pas
une erreur — un refus est un résultat.
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from amr.config import AppConfig

if TYPE_CHECKING:  # steps importe fiche : l'import reel serait circulaire.
    from amr.run.steps import ChainResult

# Les jetons de la page vitrine (site/index.html).
STYLE = """
  :root { color-scheme: dark; }
  body {
    margin: 0; padding: 40px 32px; background: #09090b; color: #e7e7ea;
    font-family: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, monospace;
    font-size: 14px; line-height: 1.65;
  }
  main { max-width: 1000px; margin: 0 auto; }
  h1, h2 { font-family: "Silkscreen", "Courier New", monospace; font-weight: 400; }
  h1 { font-size: 20px; line-height: 1.5; margin: 0 0 4px; }
  h2 { font-size: 13px; margin: 44px 0 14px; padding-bottom: 10px;
       border-bottom: 1px solid #26262b; }
  .sous-titre { color: #71717a; margin: 0 0 8px; }
  section { border: 1px solid #26262b; background: #111113; padding: 20px 22px;
            margin-bottom: 20px; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: 7px 12px; border-bottom: 1px solid #26262b; }
  th { color: #a1a1aa; font-weight: 400; }
  td.nombre, th.nombre { text-align: right; font-variant-numeric: tabular-nums; }
  .franchie { color: #16a34a; }
  .refusee { color: #fb923c; }
  .note { color: #a1a1aa; max-width: 74ch; }
  .legende { color: #71717a; max-width: 74ch; margin-top: 10px; }
  img { max-width: 100%; display: block; border: 1px solid #26262b; }
  ul { padding-left: 18px; color: #a1a1aa; }
"""


def _nombre(valeur: float, decimales: int = 4) -> str:
    """Un nombre à la française, pour une fiche en français."""
    return f"{valeur:.{decimales}f}".replace(".", ",")


def _signe(valeur: float, decimales: int = 4) -> str:
    return f"{valeur:+.{decimales}f}".replace(".", ",")


def _echappe(texte: object) -> str:
    return html.escape(str(texte))


def _section_barriere(resultat: ChainResult) -> str:
    verdict = resultat.verdict_barriere
    if verdict is None:
        return (
            "<section><h2>Barrière</h2><p class='note'>Pas évaluée : "
            "aucun résumé de benchmark.</p></section>"
        )
    mot = "franchie" if verdict.passed else "refusée"
    classe = "franchie" if verdict.passed else "refusee"
    lignes = "".join(
        f"<tr><td>{_echappe(c.name)}</td><td class='nombre'>{_nombre(c.value)}</td>"
        f"<td class='nombre'>{'≥' if c.direction == 'min' else '≤'} {_nombre(c.bound, 2)}</td>"
        f"<td class='{'franchie' if c.passed else 'refusee'}'>"
        f"{'passe' if c.passed else 'échoue'}</td></tr>"
        for c in verdict.checks
    )
    rappel = (
        ""
        if verdict.passed
        else "<p class='note'>Un refus est un résultat, pas une panne. "
        "Rien n'a été promu : mettre un modèle en service reste un geste séparé.</p>"
    )
    return (
        f"<section><h2>Barrière de promotion</h2>"
        f"<p>Barrière <span class='{classe}'>{mot}</span>.</p>"
        f"<table><tr><th>mesure</th><th class='nombre'>valeur</th>"
        f"<th class='nombre'>seuil</th><th>verdict</th></tr>{lignes}</table>{rappel}</section>"
    )


def _section_baseline(ecart: dict[str, Any] | None) -> str:
    if not ecart:
        return (
            "<section><h2>Face au modèle bête</h2>"
            "<p class='note'>Pas de comparaison disponible dans ce résumé.</p></section>"
        )
    lignes = []
    for cle, etiquette in (("pr_auc_mean", "PR-AUC"), ("f1_mean", "F1")):
        if cle not in ecart:
            continue
        meilleur, base = ecart[cle]
        lignes.append(
            f"<tr><td>{etiquette}</td><td class='nombre'>{_nombre(meilleur)}</td>"
            f"<td class='nombre'>{_nombre(base)}</td>"
            f"<td class='nombre'>{_signe(meilleur - base)}</td></tr>"
        )
    return (
        "<section><h2>Face au modèle bête</h2>"
        "<table><tr><th>mesure</th>"
        f"<th class='nombre'>{_echappe(ecart.get('winner', 'modèle'))}</th>"
        "<th class='nombre'>arbre de profondeur 2</th>"
        "<th class='nombre'>écart</th></tr>"
        + "".join(lignes)
        + "</table>"
        "<p class='legende'>L'arbre de profondeur 2 est la référence honnête. "
        "Se comparer au hasard flatte le modèle ; se comparer à un arbre à deux "
        "questions dit ce que l'apprentissage apporte vraiment.</p></section>"
    )


def _section_lignees(
    table: pd.DataFrame, figure_acp: Path | None, candidat: bool = True
) -> str:
    if not candidat:
        corps = (
            "<p class='note'>Aucun modèle : sans candidat entraîné, il n'y a rien "
            "à mesurer par lignée.</p>"
        )
    elif table.empty:
        corps = "<p class='note'>Aucune lignée n'a assez d'isolats de chaque classe.</p>"
    else:
        entetes = "".join(
            f"<th class='nombre'>{_echappe(c)}</th>" if c != "lignee" else "<th>lignée</th>"
            for c in table.columns
        )
        rangs = "".join(
            "<tr>"
            + "".join(
                f"<td>{_echappe(ligne['lignee'])}</td>"
                if colonne == "lignee"
                else f"<td class='nombre'>"
                f"{_nombre(float(ligne[colonne]), 0 if colonne == 'n_isolats' else 3)}</td>"
                for colonne in table.columns
            )
            + "</tr>"
            for _, ligne in table.iterrows()
        )
        corps = f"<table><tr>{entetes}</tr>{rangs}</table>"
    image = ""
    if figure_acp is not None:
        image = (
            f"<img src='{_echappe(figure_acp)}' alt='Projection des souches sur leurs "
            "deux premiers axes principaux'>"
            "<p class='legende'>Les deux plus grosses lignées sont nommées, le reste "
            "est groupé. Ce que ces axes séparent se lit sur la carte ; cette fiche "
            "ne le conclut pas à votre place. Le découpage garde de toute façon "
            "chaque lignée entière d'un seul côté.</p>"
        )
    return f"<section><h2>Par lignée</h2>{image}{corps}</section>"


def _section_note(note: str | None) -> str:
    if note is None:
        return (
            "<section><h2>L'antibiotique</h2>"
            "<p class='note'>Aucune note. Pour en afficher une, écrivez un fichier "
            "Markdown du même nom que la configuration, à côté d'elle.</p></section>"
        )
    return f"<section><h2>L'antibiotique</h2><pre class='note'>{_echappe(note)}</pre></section>"


def _section_etapes(resultat: ChainResult) -> str:
    def _liste(etapes: list[str], vide: str) -> str:
        if not etapes:
            return f"<li>{vide}</li>"
        return "".join(f"<li>{_echappe(e)}</li>" for e in etapes)

    return (
        "<section><h2>Étapes</h2>"
        f"<p class='note'>Faites :</p><ul>{_liste(resultat.etapes_faites, 'aucune')}</ul>"
        f"<p class='note'>Sautées, déjà à jour :</p>"
        f"<ul>{_liste(resultat.etapes_sautees, 'aucune')}</ul>"
        "<p class='legende'>Cette exécution n'écrit rien dans le registre MLflow. "
        "Pour promouvoir le modèle, <code>amr promote</code> réclame une exécution "
        "enregistrée : il faut passer par <code>amr benchmark</code>, qui refait le "
        "calcul en l'enregistrant.</p></section>"
    )


def rendre_fiche(
    config: AppConfig,
    resultat: ChainResult,
    ecart_baseline: dict[str, Any] | None,
    table: pd.DataFrame,
    note_antibiotique: str | None,
    figure_acp: Path | None = None,
    now: datetime | None = None,
    candidat: bool = True,
) -> str:
    """Rend la fiche de suivi d'une exécution, en HTML autonome."""
    quand = (now or datetime.now()).strftime("%d/%m/%Y à %H:%M")
    ecart = ecart_baseline if ecart_baseline is not None else resultat.ecart_baseline
    return (
        "<!DOCTYPE html>\n<html lang='fr'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        f"<title>Fiche de suivi — {_echappe(config.dataset)}</title>\n"
        f"<style>{STYLE}</style>\n</head>\n<body>\n<main>\n"
        f"<h1>{_echappe(config.dataset)}</h1>\n"
        f"<p class='sous-titre'>Exécution du {quand}</p>\n"
        + _section_barriere(resultat)
        + _section_baseline(ecart)
        + _section_lignees(table, figure_acp, candidat=candidat)
        + _section_note(note_antibiotique)
        + _section_etapes(resultat)
        + "\n</main>\n</body>\n</html>\n"
    )
