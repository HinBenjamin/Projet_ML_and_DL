"""Comment les souches s'organisent, et ce que cette organisation coûte."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amr.explore.structure import (
    _colonnes_de_variables,
    acp_par_lignee,
    ecrire_figure_acp,
    groupes_a_colorier,
    table_lignees,
    titre_figure,
)

LIGNEES = ("ST131", "ST405", "ST69")


@pytest.fixture
def frame_factice() -> pd.DataFrame:
    """Trois lignées, assez grandes et assez mélangées pour passer les seuils."""
    rng = np.random.default_rng(7)
    morceaux = []
    for index, lignee in enumerate(LIGNEES):
        n = 60
        bloc = pd.DataFrame(
            rng.integers(0, 2, size=(n, 12)),
            columns=[f"gene_{j}" for j in range(12)],
        )
        # Une signature propre a la lignee : l'ACP doit pouvoir les separer.
        bloc[f"gene_{index}"] = 1
        bloc["sra"] = [f"SRR{index}{k}" for k in range(n)]
        bloc["Genome.Name"] = "E. coli"
        bloc["mlst_group"] = lignee
        bloc["y"] = ([1] * 25) + ([0] * 35)
        morceaux.append(bloc)
    return pd.concat(morceaux, ignore_index=True)


@pytest.fixture
def proba(frame_factice) -> np.ndarray:
    # Un modele imparfait mais informatif : plus haut sur les resistants.
    rng = np.random.default_rng(11)
    bruit = rng.uniform(0, 0.4, size=len(frame_factice))
    return np.clip(frame_factice["y"].to_numpy() * 0.6 + bruit, 0, 1)


def test_l_acp_rend_deux_axes_et_une_variance_expliquee(frame_factice):
    resultat = acp_par_lignee(frame_factice, "mlst_group")

    assert resultat.coordonnees.shape == (len(frame_factice), 2)
    assert 0 < resultat.variance_expliquee.sum() <= 1
    assert list(resultat.lignees) == list(frame_factice["mlst_group"])


def test_l_acp_ignore_les_colonnes_de_metadonnees(frame_factice):
    # sra est du texte : s'il entrait dans l'ACP, elle leverait.
    resultat = acp_par_lignee(frame_factice, "mlst_group")

    assert np.isfinite(resultat.coordonnees.to_numpy()).all()


def test_la_table_donne_prevalence_et_rappel_par_lignee(frame_factice, proba):
    table = table_lignees(frame_factice, "y", "mlst_group", proba, threshold=0.5)

    assert list(table.columns) == [
        "lignee",
        "n_isolats",
        "prevalence",
        "rappel",
        "specificite",
    ]
    assert set(table["lignee"]) == set(LIGNEES)
    assert table["prevalence"].between(0, 1).all()


def test_la_table_exclut_les_lignees_trop_petites(frame_factice, proba):
    petite = frame_factice.iloc[:5].copy()
    petite["mlst_group"] = "ST_rare"
    elargi = pd.concat([frame_factice, petite], ignore_index=True)
    proba_elargi = np.concatenate([proba, proba[:5]])

    table = table_lignees(elargi, "y", "mlst_group", proba_elargi, threshold=0.5)

    assert "ST_rare" not in set(table["lignee"])
    assert (table["n_isolats"] >= 30).all()


def test_la_figure_est_ecrite(tmp_path, frame_factice):
    chemin = tmp_path / "acp.png"

    ecrire_figure_acp(acp_par_lignee(frame_factice, "mlst_group"), chemin)

    assert chemin.stat().st_size > 0


# --- Corrections issues de la relecture -------------------------------------


def test_la_colonne_cible_n_entre_pas_dans_l_acp(tmp_path):
    # Une config avec target: resistant ferait entrer l'etiquette comme variable.
    frame = pd.DataFrame(
        {
            "sra": [f"S{i}" for i in range(8)],
            "mlst": ["A"] * 4 + ["B"] * 4,
            "resistant": [0, 1] * 4,
            "gene_1": [0, 1, 0, 1, 1, 1, 0, 0],
            "gene_2": [1, 1, 0, 0, 1, 0, 1, 0],
        }
    )

    colonnes = _colonnes_de_variables(frame, "mlst", target="resistant")

    assert "resistant" not in colonnes
    assert set(colonnes) == {"gene_1", "gene_2"}


def test_la_figure_n_affirme_rien_que_les_mesures_ne_portent(tmp_path):
    frame = pd.DataFrame(
        {
            "mlst": ["A"] * 4 + ["B"] * 4,
            "gene_1": [0, 1, 0, 1, 1, 1, 0, 0],
            "gene_2": [1, 1, 0, 0, 1, 0, 1, 0],
        }
    )
    resultat = acp_par_lignee(frame, "mlst")
    chemin = tmp_path / "acp.png"

    ecrire_figure_acp(resultat, chemin)

    # Le titre ne doit pas affirmer ce qu'aucune mesure ne soutient ici.
    assert "les axes séparent les lignées" not in titre_figure(resultat)
    assert "%" in titre_figure(resultat)


def test_les_couleurs_nomment_les_plus_grosses_lignees_et_groupent_le_reste():
    lignees = pd.Series(["A"] * 50 + ["B"] * 30 + [f"X{i}" for i in range(40)])

    groupes = groupes_a_colorier(lignees, maximum=2)

    assert [nom for nom, _ in groupes[:2]] == ["A", "B"]
    assert groupes[-1][0] == "autres"
    # Jamais deux lignees nommees de la meme couleur.
    couleurs = [couleur for _, couleur in groupes[:-1]]
    assert len(couleurs) == len(set(couleurs))


def test_sans_reste_aucun_groupe_autres():
    lignees = pd.Series(["A"] * 5 + ["B"] * 3)

    groupes = groupes_a_colorier(lignees, maximum=2)

    assert [nom for nom, _ in groupes] == ["A", "B"]


def test_le_titre_ecrit_les_nombres_a_la_francaise():
    frame = pd.DataFrame(
        {
            "mlst": ["A"] * 4 + ["B"] * 4,
            "gene_1": [0, 1, 0, 1, 1, 1, 0, 0],
            "gene_2": [1, 1, 0, 0, 1, 0, 1, 0],
        }
    )

    titre = titre_figure(acp_par_lignee(frame, "mlst"))

    assert "." not in titre.replace("etc.", "")
    assert "," in titre
