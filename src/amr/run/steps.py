"""Reprise d'une exécution interrompue.

Un benchmark complet dure environ une heure. Une erreur à la cinquantième
minute ne doit coûter que l'étape en cours, pas l'heure entière. Chaque étape
laisse un témoin contenant l'empreinte de ses entrées ; elle est sautée quand
ce témoin concorde *et* que sa sortie est là.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from amr.data.hashing import sha256_file

ABSENT = "absent"


def empreinte_entrees(chemins: Sequence[Path]) -> str:
    """Empreinte du contenu des entrées, indépendante de leur date et de leur ordre.

    Le contenu, pas la date : un `touch` ne doit pas relancer une heure de
    calcul. Une entrée absente a une empreinte stable plutôt qu'une erreur,
    pour que l'échec vienne de l'étape qui la lit, avec son message à elle.
    """
    morceaux = sorted(
        f"{Path(c).name}:{sha256_file(Path(c)) if Path(c).is_file() else ABSENT}"
        for c in chemins
    )
    return hashlib.sha256("|".join(morceaux).encode("utf-8")).hexdigest()


def _temoin(nom_etape: str, stamps_dir: Path) -> Path:
    return Path(stamps_dir) / f"{nom_etape}.empreinte"


def marquer_faite(nom_etape: str, empreinte: str, stamps_dir: Path) -> None:
    """Note qu'une étape a réussi avec ces entrées. À n'appeler qu'après succès."""
    Path(stamps_dir).mkdir(parents=True, exist_ok=True)
    _temoin(nom_etape, stamps_dir).write_text(empreinte, encoding="utf-8")


def doit_sauter(nom_etape: str, empreinte: str, sortie: Path, stamps_dir: Path) -> bool:
    """Vrai si l'étape a déjà été faite avec ces entrées et que sa sortie est là.

    Exiger la sortie est ce qui rend une interruption sans danger : un témoin
    seul ne prouve pas que le fichier a fini d'être écrit.
    """
    temoin = _temoin(nom_etape, stamps_dir)
    if not temoin.is_file() or not Path(sortie).exists():
        return False
    return temoin.read_text(encoding="utf-8").strip() == empreinte
