"""La fiche de suivi : ce qui a tourné, ce qui en est sorti, ce qui a été refusé."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from amr.config import load_config
from amr.explore.contexte import Contexte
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
    # Sa legende dit ce qu'on voit, sans conclure a la place du lecteur.
    assert "ne le conclut pas à votre place" in html


def test_sans_figure_aucune_image_cassee(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None, figure_acp=None)

    assert "<img" not in html


# --- Corrections issues de la relecture -------------------------------------


def test_la_legende_de_l_acp_n_affirme_rien_de_non_mesure(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None, figure_acp=Path("f/acp.png"))

    assert "les axes séparent les lignées" not in html
    assert "colorée par lignée" not in html


def test_une_table_vide_faute_de_candidat_le_dit_sans_rien_affirmer():
    html = rendre_fiche(CONFIG, _resultat(), None, pd.DataFrame(), None, candidat=False)

    assert "Aucune lignée n'a assez d'isolats" not in html
    assert "Aucun modèle" in html


def test_la_fiche_dit_que_promouvoir_demande_encore_amr_benchmark(table):
    # run n'enregistre rien dans MLflow : amr promote exigerait un run tague.
    html = rendre_fiche(CONFIG, _resultat(), None, table, None)

    assert "amr benchmark" in html


# --- La planche : contexte et mutations -------------------------------------

CONTEXTE = Contexte(
    espece="Escherichia coli",
    n_espece=5935,
    n_souches=5935,
    n_resistantes=1285,
    n_sensibles=4650,
    prevalence=0.2165,
    n_lignees=423,
    plus_grosses_lignees=[("ST131", 739), ("ST73", 724), ("ST95", 518)],
    n_variables=20929,
    n_snp=198,
    n_pangenome=20731,
    genes_cibles=["acrR", "gyrA", "gyrB", "marR", "parC", "parE", "soxR"],
)

MUTATIONS = pd.DataFrame(
    {
        "mutation": ["parC Ser80Ile", "gyrA Asp87Asn"],
        "porteurs": [1223, 1210],
        "res_porteurs": [0.980, 0.978],
        "res_autres": [0.018, 0.022],
        "ecart": [0.962, 0.956],
    }
)


def test_le_contexte_apparait_sur_la_fiche(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None, contexte=CONTEXTE)

    assert "Escherichia coli" in html
    # Espace insecable fine : la typographie francaise des milliers.
    assert "5\u202f935" in html
    assert "1\u202f285" in html
    assert "423" in html
    assert "ST131" in html
    assert "gyrA" in html


def test_le_contexte_dit_d_ou_il_vient(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None, contexte=CONTEXTE)

    assert "compté dans vos données" in html


def test_la_table_des_mutations_compare_porteurs_et_autres(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None, mutations=MUTATIONS)

    assert "parC Ser80Ile" in html
    assert "98,0" in html
    # La co-occurrence ne doit jamais etre presentee comme une cause.
    assert "pas une causalité" in html
    assert "cause la résistance" not in html


def test_sans_contexte_ni_mutations_la_fiche_se_rend_quand_meme(table):
    html = rendre_fiche(CONFIG, _resultat(), None, table, None)

    assert "<html" in html
    assert "Escherichia" not in html


def test_la_fiche_embarque_ses_polices(table):
    # Un seul fichier, lisible hors ligne : sans cela Silkscreen est reclame
    # et jamais charge, et la fiche retombe sur la monospace du systeme.
    html = rendre_fiche(CONFIG, _resultat(), None, table, None)

    assert "@font-face" in html
    assert "data:font/woff2;base64," in html
