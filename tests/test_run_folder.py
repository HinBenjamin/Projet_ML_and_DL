"""Le dossier qu'une exécution laisse derrière elle."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml

from amr.config import load_config
from amr.run.folder import append_log, create_run_folder

MODELE = Path("configs/ciprofloxacin.yaml")


def _config_sur_disque_temporaire(
    tmp_path: Path, splits_dir: Path | None = None
) -> tuple[object, Path]:
    """Une config réelle dont les chemins pointent vers tmp_path.

    Les vraies données font 45 Mo : les hacher à chaque test coûterait des
    secondes pour ne rien prouver de plus.
    """
    brut = yaml.safe_load(MODELE.read_text(encoding="utf-8"))
    processed = tmp_path / "donnees.parquet"
    processed.write_bytes(b"pas un vrai parquet")
    splits = splits_dir if splits_dir is not None else tmp_path / "splits"
    if splits_dir is None:
        splits.mkdir()
        (splits / "fold_0.csv").write_text("sra\nSRR1\n", encoding="utf-8")
    brut["paths"]["processed"] = str(processed)
    brut["paths"]["splits_dir"] = str(splits)
    chemin = tmp_path / "config.yaml"
    chemin.write_text(yaml.safe_dump(brut), encoding="utf-8")
    return load_config(chemin), chemin


def test_le_dossier_contient_la_config_figee_et_les_empreintes(tmp_path):
    config, chemin = _config_sur_disque_temporaire(tmp_path)

    folder = create_run_folder(
        config, chemin, root=tmp_path / "runs", now=datetime(2026, 12, 23, 14, 5)
    )

    assert folder.path.name == "2026-12-23-1405-ciprofloxacin"
    assert (folder.path / "config.yaml").read_text(encoding="utf-8") == chemin.read_text(
        encoding="utf-8"
    )
    empreintes = json.loads((folder.path / "empreintes.json").read_text(encoding="utf-8"))
    assert set(empreintes) == {"avant"}
    assert set(empreintes["avant"]) == {"dataset", "splits", "config"}
    assert empreintes["avant"]["dataset"] != "missing"


def test_le_journal_est_du_texte_nu(tmp_path):
    config, chemin = _config_sur_disque_temporaire(tmp_path)
    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    append_log(folder, "etape benchmark : demarree")

    contenu = folder.log_path.read_text(encoding="utf-8")
    assert "etape benchmark : demarree" in contenu
    assert "\x1b[" not in contenu


def test_deux_executions_la_meme_minute_ne_s_ecrasent_pas(tmp_path):
    # Sinon une relance rapide efface le journal de la precedente.
    config, chemin = _config_sur_disque_temporaire(tmp_path)
    quand = datetime(2026, 12, 23, 14, 5)

    premier = create_run_folder(config, chemin, root=tmp_path / "runs", now=quand)
    append_log(premier, "premiere")
    second = create_run_folder(config, chemin, root=tmp_path / "runs", now=quand)

    assert second.path != premier.path
    assert "premiere" in premier.log_path.read_text(encoding="utf-8")


def test_un_dossier_de_splits_absent_n_empeche_pas_de_demarrer(tmp_path):
    # Cas cefotaxime : ni parquet nettoye ni splits. La commande doit
    # demarrer et laisser un journal, pas mourir avant la premiere etape.
    config, chemin = _config_sur_disque_temporaire(
        tmp_path, splits_dir=tmp_path / "jamais_cree"
    )

    folder = create_run_folder(config, chemin, root=tmp_path / "runs")

    empreintes = json.loads((folder.path / "empreintes.json").read_text(encoding="utf-8"))
    assert empreintes["avant"]["splits"] == "missing"
