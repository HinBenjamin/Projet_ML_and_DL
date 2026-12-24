"""Reprise d'une exécution interrompue, et enchaînement des étapes."""

from __future__ import annotations

import json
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


# --- Tache 4 : l'enchainement ------------------------------------------------

from dataclasses import dataclass  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from amr.config import load_config  # noqa: E402
from amr.run.folder import create_run_folder  # noqa: E402
from amr.run.steps import (  # noqa: E402
    BENCHMARK,
    DECOUPAGE,
    commande_decoupage,
    commande_nettoyage,
    enchainer,
    lire_note,
)

MODELE = Path("configs/ciprofloxacin.yaml")


def _config(tmp_path, avec_raw=False):
    brut = yaml.safe_load(MODELE.read_text(encoding="utf-8"))
    processed = tmp_path / "donnees.parquet"
    processed.write_bytes(b"pas un vrai parquet")
    splits = tmp_path / "splits"
    splits.mkdir(exist_ok=True)
    brut["paths"]["processed"] = str(processed)
    brut["paths"]["splits_dir"] = str(splits)
    brut["paths"]["reports_dir"] = str(tmp_path / "reports")
    if avec_raw:
        vcf = tmp_path / "variants.vcf"
        vcf.write_text("##fileformat=VCFv4.2\n", encoding="utf-8")
        csv = tmp_path / "isolats.csv"
        csv.write_text("sra\nSRR1\n", encoding="utf-8")
        brut["raw"] = {"vcf": str(vcf), "csv": str(csv)}
    chemin = tmp_path / "ciprofloxacin.yaml"
    chemin.write_text(yaml.safe_dump(brut), encoding="utf-8")
    return load_config(chemin), chemin


class _FauxCandidat:
    """Ce que la chaîne lit d'un candidat : son seuil et ses sous-groupes."""

    threshold = 0.5
    subgroups = pd.DataFrame(
        {
            "group": ["ST131"],
            "n": [160],
            "n_positive": [67],
            "recall": [0.95],
            "specificity": [0.99],
        }
    )


@dataclass
class _FauxBenchmark:
    summary: pd.DataFrame
    folds: pd.DataFrame
    calibration_method: str = "sigmoid"


def _doublures(monkeypatch, pr_auc=0.95):
    """Remplace tout ce qui coûte une heure par des doublures."""
    import amr.run.steps as etapes

    resume = pd.DataFrame(
        [{"family": "lasso", "seed": 42, "pr_auc_mean": pr_auc,
          "brier_mean": 0.02, "recall_mean": 0.93, "f1_mean": 0.93}]
    )
    faux = _FauxBenchmark(summary=resume, folds=pd.DataFrame([{"fold": 0}]))
    monkeypatch.setattr(etapes, "load_splits", lambda cfg: object())
    monkeypatch.setattr(etapes, "run_benchmark", lambda cfg, splits: faux)
    monkeypatch.setattr(etapes, "select_winner", lambda result: "lasso")
    monkeypatch.setattr(etapes, "train_candidate", lambda *a, **k: _FauxCandidat())
    monkeypatch.setattr(etapes, "load_candidate", lambda chemin: _FauxCandidat())
    monkeypatch.setattr(etapes, "save_candidate", lambda cand, chemin: None)
    monkeypatch.setattr(etapes, "baseline_gap", lambda result: None)
    # L'ACP lit le vrai parquet : hors sujet ici, et couteuse.
    monkeypatch.setattr(etapes, "_analyse", lambda config, folder: (None, None, None))
    appels: list[list[str]] = []

    def _faux_lancer(cmd, folder, etape):
        appels.append(cmd)

    monkeypatch.setattr(etapes, "_lancer", _faux_lancer)
    return appels


def test_sans_section_raw_la_chaine_demarre_au_parquet(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path)
    appels = _doublures(monkeypatch)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    resultat = enchainer(config, chemin, folder)

    assert "nettoyage" not in resultat.etapes_faites
    assert "benchmark" in resultat.etapes_faites
    assert not any("add_qrdr_snps" in " ".join(c) for c in appels)


def test_avec_section_raw_le_nettoyage_est_lance(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path, avec_raw=True)
    appels = _doublures(monkeypatch)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    resultat = enchainer(config, chemin, folder)

    assert "nettoyage" in resultat.etapes_faites
    assert any("add_qrdr_snps" in " ".join(c) for c in appels)


def test_la_commande_de_nettoyage_reprend_les_chemins_de_la_config(tmp_path):
    import sys

    config, _ = _config(tmp_path, avec_raw=True)

    cmd = commande_nettoyage(config)

    assert cmd[:3] == [sys.executable, "-m", "amr.data.add_qrdr_snps"]
    assert "--vcf" in cmd and str(config.raw.vcf) in cmd
    assert "--out-parquet" in cmd and str(config.paths.processed) in cmd


def test_la_commande_de_decoupage_vise_le_dossier_de_la_config(tmp_path):
    config, _ = _config(tmp_path)

    cmd = commande_decoupage(config)

    # make_splits, pas make_3way_splits_all_snp : c'est celui dont les sorties
    # correspondent a splits_dir des configurations livrees.
    assert cmd[:3] == [__import__("sys").executable, "-m", "amr.data.make_splits"]
    assert "--out" in cmd and str(config.paths.splits_dir) in cmd


def test_une_etape_sautee_est_notee_dans_le_journal(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")
    enchainer(config, chemin, folder)

    second = create_run_folder(config, chemin, root=tmp_path / "runs")
    # Les temoins sont partages entre executions d'une meme cible : la seconde
    # doit donc tout sauter sans qu'on lui passe quoi que ce soit.
    assert second.stamps_dir == folder.stamps_dir
    resultat = enchainer(config, chemin, second)

    assert resultat.etapes_sautees
    assert "sautee" in second.log_path.read_text(encoding="utf-8")


def test_la_barriere_est_evaluee_sans_promouvoir(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch, pr_auc=0.50)
    import amr.registry.promote as promote

    def _interdit(*a, **k):
        raise AssertionError("run ne doit jamais promouvoir")

    monkeypatch.setattr(promote, "promote_candidate", _interdit)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    resultat = enchainer(config, chemin, folder)

    assert resultat.verdict_barriere is not None
    assert resultat.verdict_barriere.passed is False


def test_la_note_est_lue_a_cote_de_la_config(tmp_path):
    (tmp_path / "ciprofloxacin.yaml").write_text("dataset: x\n", encoding="utf-8")
    (tmp_path / "ciprofloxacin.md").write_text(
        "La ciprofloxacine est une fluoroquinolone. [source]", encoding="utf-8"
    )

    assert "fluoroquinolone" in lire_note(tmp_path / "ciprofloxacin.yaml")


def test_note_absente_rend_none(tmp_path):
    (tmp_path / "cefotaxime.yaml").write_text("dataset: x\n", encoding="utf-8")

    assert lire_note(tmp_path / "cefotaxime.yaml") is None


# --- Tache 6 : l'enchainement produit la fiche -------------------------------


def test_l_enchainement_ecrit_la_fiche(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    enchainer(config, chemin, folder)

    html = folder.fiche_path.read_text(encoding="utf-8")
    assert "ST131" in html
    assert "#09090b" in html


def test_la_fiche_est_ecrite_meme_quand_la_barriere_refuse(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch, pr_auc=0.50)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    resultat = enchainer(config, chemin, folder)

    assert resultat.verdict_barriere.passed is False
    assert "refusé" in folder.fiche_path.read_text(encoding="utf-8")


# --- Corrections issues de la relecture -------------------------------------


def test_changer_la_config_refait_le_benchmark(tmp_path, monkeypatch):
    # L'empreinte du benchmark ne couvrait que le parquet : changer la grille
    # d'hyperparametres laissait servir le verdict de l'ancienne config.
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch)
    artefact = Path(config.paths.reports_dir) / "candidate.joblib"
    artefact.parent.mkdir(parents=True, exist_ok=True)
    artefact.write_bytes(b"un artefact")
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")
    enchainer(config, chemin, folder)

    config_modifiee = config.model_copy(
        update={"benchmark": config.benchmark.model_copy(update={"seeds": [7]})}
    )
    folder2 = create_run_folder(config_modifiee, chemin, root=tmp_path / "runs")
    resultat = enchainer(config_modifiee, chemin, folder2)

    assert BENCHMARK in resultat.etapes_faites
    assert BENCHMARK not in resultat.etapes_sautees


def test_un_decoupage_deja_present_est_adopte_et_non_ecrase(tmp_path, monkeypatch):
    # Les splits sont suivis par git et peuvent venir d'autres parametres :
    # les remplacer en silence peut empecher l'API de redemarrer.
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch)
    lances: list[str] = []
    monkeypatch.setattr(
        "amr.run.steps._lancer", lambda cmd, folder, etape: lances.append(etape)
    )
    splits = Path(config.paths.splits_dir)
    splits.mkdir(parents=True, exist_ok=True)
    (splits / "X_train.parquet").write_bytes(b"un decoupage existant")
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    resultat = enchainer(config, chemin, folder)

    assert DECOUPAGE not in lances
    assert (splits / "X_train.parquet").read_bytes() == b"un decoupage existant"
    assert "adopte" in folder.log_path.read_text(encoding="utf-8")
    assert DECOUPAGE in resultat.etapes_sautees


def test_une_acp_qui_manque_de_memoire_ne_coute_pas_la_fiche(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch)
    import amr.run.steps as etapes

    def _explose(config, folder):
        raise MemoryError("5935 x 20929 en dense")

    monkeypatch.setattr(etapes, "_analyse", _explose)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    enchainer(config, chemin, folder)

    assert folder.fiche_path.is_file()
    assert "acp" in folder.log_path.read_text(encoding="utf-8")


def test_un_resume_inexploitable_laisse_la_barriere_vide_sans_planter(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch)
    reports = Path(config.paths.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "candidate.joblib").write_bytes(b"un artefact")
    # Un resume d'une version anterieure : pas de colonne family.
    (reports / "benchmark_summary.csv").write_text("autre\n1\n", encoding="utf-8")
    import amr.run.steps as etapes

    monkeypatch.setattr(etapes, "doit_sauter", lambda *a, **k: True)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    resultat = enchainer(config, chemin, folder)

    assert resultat.verdict_barriere is None
    assert folder.fiche_path.is_file()
    assert "inexploitable" in folder.log_path.read_text(encoding="utf-8")


def test_les_empreintes_decrivent_aussi_l_etat_d_apres(tmp_path, monkeypatch):
    config, chemin = _config(tmp_path)
    _doublures(monkeypatch)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    enchainer(config, chemin, folder)

    empreintes = json.loads((folder.path / "empreintes.json").read_text(encoding="utf-8"))
    assert set(empreintes) == {"avant", "apres"}
