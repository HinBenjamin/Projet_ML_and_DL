"""Reprise d'une exécution interrompue, et enchaînement des étapes."""

from __future__ import annotations

from pathlib import Path

from amr.run.steps import doit_sauter, empreinte_entrees, marquer_faite


def test_premiere_execution_ne_saute_rien(tmp_path):
    assert doit_sauter("benchmark", "abc", tmp_path / "absent.csv", tmp_path) is False


def test_etape_sautee_si_sortie_presente_et_empreinte_inchangee(tmp_path):
    sortie = tmp_path / "resultat.csv"
    sortie.write_text("x", encoding="utf-8")
    marquer_faite("benchmark", "abc", tmp_path)

    assert doit_sauter("benchmark", "abc", sortie, tmp_path) is True


def test_empreinte_changee_refait_l_etape(tmp_path):
    sortie = tmp_path / "resultat.csv"
    sortie.write_text("x", encoding="utf-8")
    marquer_faite("benchmark", "abc", tmp_path)

    assert doit_sauter("benchmark", "def", sortie, tmp_path) is False


def test_sortie_disparue_refait_l_etape(tmp_path):
    # Interruption en cours : le temoin existe, la sortie non.
    marquer_faite("benchmark", "abc", tmp_path)

    assert doit_sauter("benchmark", "abc", tmp_path / "absent.csv", tmp_path) is False


def test_deux_etapes_ne_se_confondent_pas(tmp_path):
    sortie = tmp_path / "resultat.csv"
    sortie.write_text("x", encoding="utf-8")
    marquer_faite("benchmark", "abc", tmp_path)

    assert doit_sauter("decoupage", "abc", sortie, tmp_path) is False


def test_l_empreinte_suit_le_contenu_pas_la_date(tmp_path):
    fichier = tmp_path / "entree.csv"
    fichier.write_text("meme contenu", encoding="utf-8")
    avant = empreinte_entrees([fichier])

    fichier.touch()  # date modifiee, contenu identique
    assert empreinte_entrees([fichier]) == avant

    fichier.write_text("autre contenu", encoding="utf-8")
    assert empreinte_entrees([fichier]) != avant


def test_une_entree_absente_a_une_empreinte_stable(tmp_path):
    # Le nettoyage peut etre demande avant que son entree existe : l'empreinte
    # doit repondre au lieu de lever, pour que l'erreur vienne de l'etape.
    assert empreinte_entrees([tmp_path / "absent.vcf"]) == empreinte_entrees(
        [tmp_path / "absent.vcf"]
    )


def test_l_ordre_des_entrees_ne_change_pas_l_empreinte(tmp_path):
    un, deux = tmp_path / "a.csv", tmp_path / "b.csv"
    un.write_text("a", encoding="utf-8")
    deux.write_text("b", encoding="utf-8")

    assert empreinte_entrees([un, deux]) == empreinte_entrees([deux, un])
