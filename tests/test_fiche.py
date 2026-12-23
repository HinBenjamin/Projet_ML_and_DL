"""La fiche de suivi : ce qui a tourné, ce qui en est sorti, ce qui a été refusé."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from amr.config import load_config
from amr.registry.gate import GateCheck, GateResult
from amr.run.fiche import rendre_fiche
from amr.run.steps import ChainResult

CONFIG = load_config(Path("configs/ciprofloxacin.yaml"))

# Les vrais chiffres de la ciprofloxacine : le lasso ne devance l'arbre de
# profondeur 2 que de 0,046 de PR-AUC. La fiche doit montrer les deux.
ECART = {
    "winner": "lasso",
    "pr_auc_mean": (0.9668, 0.9213),
    "f1_mean": (0.9355, 0.9083),
}


@pytest.fixture
def table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lignee": ["ST131", "ST405"],
            "n_isolats": [160, 68],
            "prevalence": [0.42, 0.41],
            "rappel": [0.95, 0.78],
            "specificite": [0.99, 0.97],
        }
    )


def _verdict(passed: bool) -> GateResult:
    return GateResult(
        passed=passed,
        checks=(
            GateCheck(
                name="pr_auc",
                value=0.9668 if passed else 0.4707,
                bound=0.90,
                direction="min",
                passed=passed,
                reason="pr_auc PASS" if passed else "pr_auc FAIL",
            ),
        ),
    )


def _resultat(passed: bool = True) -> ChainResult:
    return ChainResult(
        etapes_faites=["decoupage", "validation", "benchmark", "barriere"],
        etapes_sautees=[],
        verdict_barriere=_verdict(passed),
        ecart_baseline=ECART,
    )


def test_la_fiche_montre_le_modele_bete_a_cote_du_modele(table):
    html = rendre_fiche(CONFIG, _resultat(), ECART, table, "La ciprofloxacine…")

    assert "0,9213" in html
    assert "profondeur 2" in html
    # L'ecart lui-meme, pour qu'on ne lise pas 0,9668 tout seul.
    assert "+0,0455" in html


def test_un_refus_de_la_barriere_se_rend_quand_meme(table):
    html = rendre_fiche(CONFIG, _resultat(passed=False), None, table, None)

    assert "refusé" in html
    assert "0,4707" in html


def test_note_absente_dite_en_clair(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, note_antibiotique=None)

    assert "Aucune note" in html


def test_la_note_fournie_est_recopiee(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, "Fluoroquinolone. [Dupont 2024]")

    assert "Fluoroquinolone. [Dupont 2024]" in html
    assert "Aucune note" not in html


def test_la_fiche_reprend_les_jetons_de_la_vitrine(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None)

    assert "#09090b" in html
    assert "Silkscreen" in html
    assert "border-radius" not in html


def test_la_table_par_lignee_est_rendue(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None)

    assert "ST131" in html and "ST405" in html


def test_la_figure_est_liee_quand_elle_existe(table):
    html = rendre_fiche(
        CONFIG, _resultat(), None, table, None, figure_acp=Path("figures/acp.png")
    )

    assert "figures/acp.png" in html
    # Sa legende doit dire ce qu'elle montre vraiment.
    assert "structure de population" in html


def test_sans_figure_aucune_image_cassee(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None, figure_acp=None)

    assert "<img" not in html
