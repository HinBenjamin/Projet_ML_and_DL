"""Le dossier qu'une exécution laisse derrière elle.

Tout ce qu'il faut pour comprendre ce qui a tourné, et pour le refaire : la
configuration telle qu'elle a servi, l'empreinte de ses entrées, le journal,
la fiche et les figures. Le journal est en texte nu, pour être collé dans un
rapport de bug sans se battre avec la mise en forme.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from amr.config import AppConfig
from amr.registry.mlflow_utils import config_hash, dataset_sha256, split_sha256


@dataclass(frozen=True)
class RunFolder:
    path: Path
    log_path: Path
    fiche_path: Path
    figures_dir: Path
    stamps_dir: Path


def create_run_folder(
    config: AppConfig,
    config_path: Path,
    root: Path = Path("runs"),
    now: datetime | None = None,
) -> RunFolder:
    """Crée le dossier d'une exécution et y fige sa configuration."""
    quand = now or datetime.now()
    base = f"{quand:%Y-%m-%d-%H%M}-{config.dataset}"
    path = root / base
    # Deux executions dans la meme minute arrivent des qu'une etape est sautee :
    # sans suffixe, la seconde ecraserait le journal de la premiere.
    suffixe = 2
    while path.exists():
        path = root / f"{base}-{suffixe}"
        suffixe += 1

    figures_dir = path / "figures"
    # Les temoins vivent HORS du dossier d'execution, et sont partages par
    # toutes les executions de la meme cible. Dans le dossier, chaque
    # execution repartirait d'un dossier vide et plus rien ne serait jamais
    # saute : la reprise ne servirait a rien.
    stamps_dir = root / ".temoins" / config.dataset
    for repertoire in (path, figures_dir):
        repertoire.mkdir(parents=True)
    stamps_dir.mkdir(parents=True, exist_ok=True)

    (path / "config.yaml").write_text(
        Path(config_path).read_text(encoding="utf-8"), encoding="utf-8"
    )
    ecrire_empreintes(path, config, moment="avant")

    return RunFolder(
        path=path,
        log_path=path / "journal.txt",
        fiche_path=path / "fiche.html",
        figures_dir=figures_dir,
        stamps_dir=stamps_dir,
    )


def empreintes_actuelles(config: AppConfig) -> dict[str, str]:
    """Les trois empreintes, sans exiger que les fichiers existent.

    Avant la première exécution, ni le parquet nettoyé ni les splits ne sont
    là : les hacher doit dire « absent », pas faire tomber la commande avant
    qu'elle ait écrit la moindre ligne de journal.
    """
    try:
        splits = split_sha256(config)
    except (FileNotFoundError, NotADirectoryError):
        splits = "missing"
    return {
        "dataset": dataset_sha256(config),
        "splits": splits,
        "config": config_hash(config),
    }


def ecrire_empreintes(path: Path, config: AppConfig, moment: str) -> None:
    """Écrit (ou complète) empreintes.json.

    Écrites une fois pour toutes avant l'exécution, elles décriraient l'état
    d'avant le découpage : le fichier dont tout l'objet est la traçabilité
    serait faux dès que la chaîne produit quelque chose.
    """
    fichier = path / "empreintes.json"
    contenu = json.loads(fichier.read_text(encoding="utf-8")) if fichier.is_file() else {}
    contenu[moment] = empreintes_actuelles(config)
    fichier.write_text(
        json.dumps(contenu, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def append_log(folder: RunFolder, ligne: str) -> None:
    """Ajoute une ligne horodatée au journal, en texte nu."""
    horodatage = datetime.now().isoformat(timespec="seconds")
    with folder.log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{horodatage}  {ligne}\n")
