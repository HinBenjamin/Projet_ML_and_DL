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

import base64
import html
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from amr.config import AppConfig
from amr.explore.contexte import Contexte

if TYPE_CHECKING:  # steps importe fiche : l'import reel serait circulaire.
    from amr.run.steps import ChainResult

POLICES = (("Silkscreen", "silkscreen-400-latin.woff2"),
           ("JetBrains Mono", "jetbrains-mono-400-latin.woff2"))


@lru_cache(maxsize=1)
def _font_face() -> str:
    """Les polices incorporées, pour que la fiche soit un seul fichier.

    Sans elles la feuille réclame Silkscreen, le système ne l'a pas, et la
    fiche retombe sur sa monospace par défaut : elle ne ressemble plus à la
    vitrine. Incorporées, elle s'archive et se relit hors ligne telle quelle.
    """
    dossier = Path(__file__).parent / "fonts"
    morceaux = []
    for nom, fichier in POLICES:
        chemin = dossier / fichier
        if not chemin.is_file():
            continue
        b64 = base64.b64encode(chemin.read_bytes()).decode("ascii")
        morceaux.append(
            f"@font-face{{font-family:'{nom}';font-style:normal;font-weight:400;"
            f"font-display:swap;src:url(data:font/woff2;base64,{b64}) format('woff2');}}"
        )
    return "".join(morceaux)


# Les jetons de la page vitrine (site/index.html).
STYLE = """
  :root { color-scheme: dark; }
  body {
    margin: 0; padding: 40px 32px; background: #09090b; color: #e7e7ea;
    font-family: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, monospace;
    font-size: 14px; line-height: 1.65;
  }
  main { max-width: 1180px; margin: 0 auto; }
  .grille { display: grid; grid-template-columns: 1fr 1fr; border: 1px solid #26262b; }
  .case { border-right: 1px solid #26262b; border-bottom: 1px solid #26262b;
          padding: 16px 18px; background: #0d0d0f; }
  .case:nth-child(2n) { border-right: none; }
  .case.large { grid-column: 1 / -1; border-right: none; }
  dl.faits { margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 4px 16px; }
  dl.faits dt { color: #52525b; font-size: 11px; }
  dl.faits dd { margin: 0; }
  dl.faits dd em { font-style: normal; color: #71717a; }
  .barre-classes { display: flex; height: 10px; margin: 14px 0 6px; }
  .barre-classes i { display: block; }
  .cle { display: flex; gap: 18px; color: #71717a; font-size: 11px; }
  .pastille { display: inline-block; width: 8px; height: 8px; margin-right: 6px; }
  .vide { border: 1px dashed #3f3f46; padding: 14px 16px; color: #71717a; }
  .deux-colonnes { display: grid; grid-template-columns: 1fr 1fr; gap: 0 28px; }
  h1, h2 { font-family: "Silkscreen", "Courier New", monospace; font-weight: 400; }
  h1 { font-size: 20px; line-height: 1.5; margin: 0 0 4px; }
  h2 { font-size: 10px; color: #52525b; margin: 0 0 12px; }
  .sous-titre { color: #71717a; margin: 0 0 8px; }
  h1 .cible { font-family: var(--mono, monospace); font-size: 13px; color: #71717a; }
  section { border: 0; padding: 0; margin: 0; }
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


def _entier(valeur: int) -> str:
    """5 935, avec l'espace insécable que le français met aux milliers."""
    return f"{valeur:,}".replace(",", "\u202f")


def _signe(valeur: float, decimales: int = 4) -> str:
    return f"{valeur:+.{decimales}f}".replace(".", ",")


def _echappe(texte: object) -> str:
    return html.escape(str(texte))


def _section_barriere(resultat: ChainResult) -> str:
    verdict = resultat.verdict_barriere
    if verdict is None:
        return (
            "<div class='case'><h2>Barrière</h2><p class='note'>Pas évaluée : "
            "aucun résumé de benchmark.</p></div>"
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
        f"<div class='case'><h2>Barrière de promotion</h2>"
        f"<p>Barrière <span class='{classe}'>{mot}</span>.</p>"
        f"<table><tr><th>mesure</th><th class='nombre'>valeur</th>"
        f"<th class='nombre'>seuil</th><th>verdict</th></tr>{lignes}</table>{rappel}</div>"
    )


def _section_baseline(ecart: dict[str, Any] | None) -> str:
    if not ecart:
        return (
            "<div class='case'><h2>Face au modèle bête</h2>"
            "<p class='note'>Pas de comparaison disponible dans ce résumé.</p></div>"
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
        "<div class='case'><h2>Face au modèle bête</h2>"
        "<table><tr><th>mesure</th>"
        f"<th class='nombre'>{_echappe(ecart.get('winner', 'modèle'))}</th>"
        "<th class='nombre'>arbre de profondeur 2</th>"
        "<th class='nombre'>écart</th></tr>"
        + "".join(lignes)
        + "</table>"
        "<p class='legende'>L'arbre de profondeur 2 est la référence honnête. "
        "Se comparer au hasard flatte le modèle ; se comparer à un arbre à deux "
        "questions dit ce que l'apprentissage apporte vraiment.</p></div>"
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
    return f"<div class='case large'><h2>Par lignée</h2>{image}{corps}</div>"


def _section_note(note: str | None) -> str:
    if note is None:
        return (
            "<div class='case large'><h2>L'antibiotique</h2>"
            "<div class='vide'><p style='margin:0 0 10px'>Aucune note pour cette "
            "cible. Écrivez un fichier Markdown du même nom que la configuration, à "
            "côté d'elle : la fiche le recopie tel quel, ici, sans rien y ajouter.</p>"
            "<p style='margin:0;color:#52525b'>La molécule et sa classe · le mécanisme "
            "de résistance · l'espèce et son contexte clinique · les sources. Rien de "
            "ce bloc n'est généré : ce que vous n'écrivez pas ne s'affiche pas.</p>"
            "</div></div>"
        )
    return (
        "<div class='case large'><h2>L'antibiotique</h2>"
        f"<pre class='note'>{_echappe(note)}</pre></div>"
    )


def _section_etapes(resultat: ChainResult) -> str:
    def _liste(etapes: list[str], vide: str) -> str:
        if not etapes:
            return f"<li>{vide}</li>"
        return "".join(f"<li>{_echappe(e)}</li>" for e in etapes)

    return (
        "<div class='case large'><h2>Étapes</h2>"
        "<div class='deux-colonnes'>"
        f"<div><p class='note'>Faites :</p>"
        f"<ul>{_liste(resultat.etapes_faites, 'aucune')}</ul></div>"
        f"<div><p class='note'>Sautées, déjà à jour :</p>"
        f"<ul>{_liste(resultat.etapes_sautees, 'aucune')}</ul></div></div>"
        "<p class='legende'>Cette exécution n'écrit rien dans le registre MLflow. "
        "Pour promouvoir le modèle, <code>amr promote</code> réclame une exécution "
        "enregistrée : il faut passer par <code>amr benchmark</code>, qui refait le "
        "calcul en l'enregistrant.</p></div>"
    )


def _section_contexte(contexte: Contexte | None) -> str:
    """Les faits bruts du jeu, tous comptés, aucun emprunté."""
    if contexte is None:
        return ""
    espece = (
        f"<i>{_echappe(contexte.espece)}</i> "
        f"<em>— {_entier(contexte.n_espece)} génomes sur {_entier(contexte.n_souches)}</em>"
        if contexte.espece
        else "<em>non renseignée : pas de colonne Genome.Name</em>"
    )
    lignees = ", ".join(
        f"{_echappe(n)} ({_entier(c)})" for n, c in contexte.plus_grosses_lignees
    )
    part = contexte.prevalence * 100
    return (
        "<div class='case'><h2>Ce qui a été étudié</h2><dl class='faits'>"
        f"<dt>espèce</dt><dd>{espece}</dd>"
        f"<dt>souches</dt><dd>{_entier(contexte.n_souches)} "
        f"<em>— {_entier(contexte.n_resistantes)} résistantes, "
        f"{_entier(contexte.n_sensibles)} sensibles</em></dd>"
        f"<dt>lignées</dt><dd>{_entier(contexte.n_lignees)} <em>— {lignees}</em></dd>"
        f"<dt>variables</dt><dd>{_entier(contexte.n_variables)} "
        f"<em>— {_entier(contexte.n_pangenome)} gènes de pangénome, "
        f"{_entier(contexte.n_snp)} SNP</em></dd>"
        f"<dt>gènes ciblés</dt><dd>{_echappe(', '.join(contexte.genes_cibles))}</dd>"
        "</dl>"
        f"<div class='barre-classes'><i style='background:#8b5cf6;width:{part:.1f}%'></i>"
        f"<i style='background:#16a34a;width:{100 - part:.1f}%'></i></div>"
        "<div class='cle'>"
        f"<span><i class='pastille' style='background:#8b5cf6'></i>résistantes "
        f"{_nombre(part, 1)} %</span>"
        f"<span><i class='pastille' style='background:#16a34a'></i>sensibles "
        f"{_nombre(100 - part, 1)} %</span></div>"
        "<p class='legende'>Tout ce bloc est compté dans vos données ; rien n'y vient "
        "de la littérature.</p></div>"
    )


def _section_mutations(mutations: pd.DataFrame | None) -> str:
    """Les mutations qui vont de pair avec la résistance, dans ce jeu."""
    if mutations is None or mutations.empty:
        return ""
    rangs = "".join(
        f"<tr><td style='color:#a78bfa'>{_echappe(r['mutation'])}</td>"
        f"<td class='nombre'>{_entier(int(r['porteurs']))}</td>"
        f"<td class='nombre franchie'>{_nombre(r['res_porteurs'] * 100, 1)} %</td>"
        f"<td class='nombre' style='color:#52525b'>"
        f"{_nombre(r['res_autres'] * 100, 1)} %</td></tr>"
        for _, r in mutations.iterrows()
    )
    return (
        "<div class='case'><h2>Mutations et résistance, mesurées ici</h2>"
        "<table><tr><th>mutation</th><th class='nombre'>porteurs</th>"
        "<th class='nombre'>résistants parmi eux</th>"
        "<th class='nombre'>parmi les autres</th></tr>"
        f"{rangs}</table>"
        "<p class='legende'>Co-occurrence observée dans ce jeu, pas une causalité : "
        "ces mutations sont aussi très inégalement réparties entre lignées. Seules "
        "celles portées par assez de souches sont montrées.</p></div>"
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
    contexte: Contexte | None = None,
    mutations: pd.DataFrame | None = None,
) -> str:
    """Rend la fiche de suivi d'une exécution, en HTML autonome."""
    quand = (now or datetime.now()).strftime("%d/%m/%Y à %H:%M")
    ecart = ecart_baseline if ecart_baseline is not None else resultat.ecart_baseline
    return (
        "<!DOCTYPE html>\n<html lang='fr'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        f"<title>Crible — fiche de suivi, {_echappe(config.dataset)}</title>\n"
        f"<style>{_font_face()}{STYLE}</style>\n</head>\n<body>\n<main>\n"
        f"<h1>crible <span class='cible'>· {_echappe(config.dataset)}</span></h1>\n"
        f"<p class='sous-titre'>Exécution du {quand}</p>\n"
        + "<div class='grille'>"
        + _section_contexte(contexte)
        + _section_mutations(mutations)
        + _section_barriere(resultat)
        + _section_baseline(ecart)
        + _section_etapes(resultat)
        + _section_lignees(table, figure_acp, candidat=candidat)
        + _section_note(note_antibiotique)
        + "</div>\n</main>\n</body>\n</html>\n"
    )
