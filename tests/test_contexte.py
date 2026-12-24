"""Ce que le jeu de données dit de lui-même, sans rien emprunter à la littérature."""

from __future__ import annotations

import pandas as pd
import pytest

from amr.explore.contexte import Contexte, association_mutations, decrire_jeu


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sra": [f"S{i}" for i in range(10)],
            "Genome.Name": ["Escherichia coli souche " + str(i) for i in range(10)],
            "mlst_group": ["ST131"] * 5 + ["ST73"] * 3 + ["ST95"] * 2,
            "y": [1, 1, 1, 0, 0, 1, 0, 0, 0, 0],
            "SNP_gyrA_Ser83Leu": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            "SNP_parC_Ser80Ile": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            "gene_abc": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            "gene_def": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )


def test_le_contexte_compte_ce_qu_il_y_a(frame):
    c = decrire_jeu(frame, target="y", groups_column="mlst_group")

    assert isinstance(c, Contexte)
    assert c.n_souches == 10
    assert c.n_resistantes == 4
    assert c.n_sensibles == 6
    assert c.prevalence == pytest.approx(0.4)
    assert c.n_lignees == 3
    assert c.plus_grosses_lignees == [("ST131", 5), ("ST73", 3), ("ST95", 2)]


def test_le_contexte_separe_les_snp_des_genes(frame):
    c = decrire_jeu(frame, target="y", groups_column="mlst_group")

    assert c.n_snp == 2
    assert c.n_pangenome == 2
    assert c.genes_cibles == ["gyrA", "parC"]


def test_l_espece_vient_des_noms_de_genomes(frame):
    c = decrire_jeu(frame, target="y", groups_column="mlst_group")

    assert c.espece == "Escherichia coli"
    assert c.n_espece == 10


def test_plusieurs_especes_sont_dites_sans_en_choisir_une():
    frame = pd.DataFrame(
        {
            "Genome.Name": ["Escherichia coli A", "Klebsiella pneumoniae B"],
            "mlst_group": ["ST1", "ST2"],
            "y": [1, 0],
            "gene_a": [1, 0],
        }
    )

    c = decrire_jeu(frame, target="y", groups_column="mlst_group")

    assert c.espece == "2 espèces"
    assert c.n_espece == 1


def test_sans_colonne_d_espece_le_contexte_le_dit():
    frame = pd.DataFrame({"mlst_group": ["ST1"], "y": [1], "gene_a": [1]})

    c = decrire_jeu(frame, target="y", groups_column="mlst_group")

    assert c.espece is None


def test_l_association_compare_porteurs_et_non_porteurs(frame):
    t = association_mutations(frame, target="y", min_porteurs=3)

    assert list(t.columns) == ["mutation", "porteurs", "res_porteurs", "res_autres", "ecart"]
    ligne = t.iloc[0]
    assert ligne["mutation"] == "gyrA Ser83Leu"
    assert ligne["porteurs"] == 3
    assert ligne["res_porteurs"] == pytest.approx(1.0)
    assert ligne["res_autres"] == pytest.approx(1 / 7)


def test_une_mutation_trop_rare_est_ecartee(frame):
    # Sous le seuil, un pourcentage sur deux souches ne veut rien dire.
    t = association_mutations(frame, target="y", min_porteurs=3)

    assert "parC Ser80Ile" not in list(t["mutation"])


def test_sans_snp_la_table_est_vide_et_non_une_erreur():
    frame = pd.DataFrame({"y": [1, 0], "gene_a": [1, 0], "mlst_group": ["A", "B"]})

    t = association_mutations(frame, target="y")

    assert t.empty
    assert list(t.columns) == ["mutation", "porteurs", "res_porteurs", "res_autres", "ecart"]
