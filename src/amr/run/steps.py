"""Reprise d'une exécution interrompue.

Un benchmark complet dure environ une heure. Une erreur à la cinquantième
minute ne doit coûter que l'étape en cours, pas l'heure entière. Chaque étape
laisse un témoin contenant l'empreinte de ses entrées ; elle est sautée quand
ce témoin concorde *et* que sa sortie est là.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from amr.benchmark import (
    baseline_gap,
    load_candidate,
    run_benchmark,
    save_candidate,
    select_winner,
    train_candidate,
)
from amr.config import AppConfig
from amr.data.hashing import sha256_file
from amr.data.loader import load_splits
from amr.explore.contexte import Contexte, association_mutations, decrire_jeu
from amr.explore.structure import acp_par_lignee, ecrire_figure_acp, table_depuis_subgroups
from amr.registry.gate import GateResult, evaluate_gate
from amr.registry.mlflow_utils import config_hash, split_sha256
from amr.registry.promote import CV_METRIC_SOURCES
from amr.run.fiche import rendre_fiche
from amr.run.folder import RunFolder, append_log, ecrire_empreintes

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


# --- L'enchaînement ---------------------------------------------------------

NETTOYAGE = "nettoyage"
DECOUPAGE = "decoupage"
VALIDATION = "validation"
BENCHMARK = "benchmark"
BARRIERE = "barriere"
ACP = "acp"
FICHE = "fiche"


@dataclass
class ChainResult:
    etapes_faites: list[str] = field(default_factory=list)
    etapes_sautees: list[str] = field(default_factory=list)
    verdict_barriere: GateResult | None = None
    # Au-dela du plan : les taches 6 et 7 en ont besoin pour la fiche, et rien
    # d'autre ne les porte.
    ecart_baseline: dict[str, Any] | None = None
    candidate: Any = None


class EtapeError(RuntimeError):
    """Une étape lancée en sous-processus a échoué."""


def commande_nettoyage(config: AppConfig) -> list[str]:
    assert config.raw is not None
    processed = Path(config.paths.processed)
    return [
        sys.executable, "-m", "amr.data.add_qrdr_snps",
        "--vcf", str(config.raw.vcf),
        "--csv", str(config.raw.csv),
        "--out-csv", str(processed.with_suffix(".csv")),
        "--out-parquet", str(processed),
        "--min-carriers", str(config.raw.min_carriers),
        "--max-carriers", str(config.raw.max_carriers),
    ]


def commande_decoupage(config: AppConfig) -> list[str]:
    """make_splits, pas make_3way_splits_all_snp.

    Le plan nommait le second ; ses sorties par defaut visent
    data/splits_all_snp_3way, alors que les configurations livrees attendent
    celles de make_splits. On ne passe ni --n-splits ni --seed : le n_splits de
    la configuration est le nombre de plis de validation croisee, une autre
    grandeur que le nombre de folds du decoupage.
    """
    return [
        sys.executable, "-m", "amr.data.make_splits",
        "--data", str(config.paths.processed),
        "--out", str(config.paths.splits_dir),
    ]


def lire_note(config_path: Path) -> str | None:
    """La note écrite à la main à côté de la configuration, ou None."""
    note = Path(config_path).with_suffix(".md")
    return note.read_text(encoding="utf-8") if note.is_file() else None


def _lancer(cmd: list[str], folder: RunFolder, etape: str) -> None:
    """Lance un sous-processus et recopie toute sa sortie dans le journal."""
    append_log(folder, f"etape {etape} : lancement de {' '.join(cmd)}")
    issue = subprocess.run(cmd, capture_output=True, text=True)
    for flux, texte in (("sortie", issue.stdout), ("erreurs", issue.stderr)):
        if texte:
            append_log(folder, f"etape {etape} : {flux} :\n{texte.rstrip()}")
    if issue.returncode != 0:
        append_log(folder, f"etape {etape} : ECHEC, code {issue.returncode}")
        raise EtapeError(f"{etape} a echoue (code {issue.returncode})")


def _cv_metrics(resume: pd.DataFrame, famille: str) -> dict[str, float]:
    """Les métriques de validation croisée du gagnant, pour la barrière."""
    lignes = resume[resume["family"] == famille]
    return {
        cle: float(lignes[colonne].mean()) for cle, colonne in CV_METRIC_SOURCES.items()
    }


@dataclass
class _ResumeSeul:
    """De quoi rappeler baseline_gap quand le benchmark a été sauté."""

    summary: pd.DataFrame


def _empreinte_splits(config: AppConfig) -> str:
    """L'empreinte du découpage, ou « missing » s'il n'existe pas encore."""
    try:
        return split_sha256(config)
    except (FileNotFoundError, NotADirectoryError):
        return "missing"


def enchainer(config: AppConfig, config_path: Path, folder: RunFolder) -> ChainResult:
    """Enchaîne les étapes, en sautant celles qui sont déjà à jour.

    Ne promeut jamais : la barrière est évaluée et rapportée, mettre un modèle
    en production reste un geste délibéré.
    """
    resultat = ChainResult()
    reports_dir = Path(config.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    processed = Path(config.paths.processed)
    splits_dir = Path(config.paths.splits_dir)
    resume_csv = reports_dir / "benchmark_summary.csv"

    def _empreinte(entrees: list[Path], sceau: str = "") -> str:
        base = empreinte_entrees(entrees)
        return base if not sceau else f"{base}:{sceau}"

    def _etape(nom: str, entrees: list[Path], sortie: Path, sceau: str = "") -> bool:
        """Vrai s'il faut vraiment faire l'étape."""
        if doit_sauter(nom, _empreinte(entrees, sceau), sortie, folder.stamps_dir):
            append_log(folder, f"etape {nom} : sautee, deja a jour")
            resultat.etapes_sautees.append(nom)
            return False
        return True

    def _finir(nom: str, entrees: list[Path], sceau: str = "") -> None:
        marquer_faite(nom, _empreinte(entrees, sceau), folder.stamps_dir)
        append_log(folder, f"etape {nom} : terminee")
        resultat.etapes_faites.append(nom)

    if config.raw is not None:
        entrees = [Path(config.raw.vcf), Path(config.raw.csv)]
        if _etape(NETTOYAGE, entrees, processed):
            _lancer(commande_nettoyage(config), folder, NETTOYAGE)
            _finir(NETTOYAGE, entrees)
    else:
        append_log(folder, "etape nettoyage : absente, la config n'a pas de section raw")

    if _etape(DECOUPAGE, [processed], splits_dir):
        # Les splits sont suivis par git et peuvent venir d'autres parametres
        # (--n-splits, --seed). Les remplacer en silence salit le depot et,
        # si un modele promu a ete entraine dessus, empeche l'API de
        # redemarrer (serving/bundle.py compare les empreintes).
        if any(splits_dir.glob("*.parquet")):
            append_log(
                folder,
                f"etape decoupage : adopte le decoupage deja present dans {splits_dir} "
                "(pas de temoin, mais des fichiers). Pour le refaire, videz ce dossier.",
            )
            resultat.etapes_sautees.append(DECOUPAGE)
            _finir(DECOUPAGE, [processed])
        else:
            _lancer(commande_decoupage(config), folder, DECOUPAGE)
            _finir(DECOUPAGE, [processed])

    # Validation : pas de fichier de sortie, donc jamais sautee. Elle est
    # rapide, et c'est elle qui dit tot qu'un decoupage est inutilisable.
    splits = load_splits(config)
    append_log(folder, "etape validation : splits charges")
    resultat.etapes_faites.append(VALIDATION)

    # Le parquet seul ne suffit pas : changer la grille d'hyperparametres ou
    # regenerer les splits laisserait servir le verdict de l'ancienne config.
    gagnant: str | None
    entrees_benchmark = [processed]
    sceau_benchmark = f"{config_hash(config)}:{_empreinte_splits(config)}"
    if _etape(
        BENCHMARK,
        entrees_benchmark,
        reports_dir / "candidate.joblib",
        sceau=sceau_benchmark,
    ):
        issue = run_benchmark(config, splits)
        gagnant = select_winner(issue)
        resultat.candidate = train_candidate(
            config, splits, family=gagnant, calibration_method=issue.calibration_method
        )
        issue.summary.to_csv(resume_csv, index=False)
        issue.folds.to_csv(reports_dir / "benchmark_folds.csv", index=False)
        save_candidate(resultat.candidate, reports_dir / "candidate.joblib")
        resume = issue.summary
        _finir(BENCHMARK, entrees_benchmark, sceau=sceau_benchmark)
    else:
        resume = pd.read_csv(resume_csv) if resume_csv.is_file() else pd.DataFrame()
        try:
            gagnant = select_winner(_ResumeSeul(resume)) if not resume.empty else None
        except (KeyError, ValueError) as exc:
            # Un resume d'une version anterieure, ou d'un autre outil.
            append_log(folder, f"etape barriere : resume inexploitable, {exc}")
            resume, gagnant = pd.DataFrame(), None

    if gagnant is not None and not resume.empty:
        try:
            ecart = baseline_gap(_ResumeSeul(resume))
            verdict_barriere = evaluate_gate(_cv_metrics(resume, gagnant), config.gate)
        except (KeyError, ValueError) as exc:
            append_log(folder, f"etape barriere : resume inexploitable, {exc}")
        else:
            resultat.ecart_baseline = ecart
            resultat.verdict_barriere = verdict_barriere
            verdict = "franchie" if verdict_barriere.passed else "refusee"
            append_log(folder, f"etape barriere : {verdict}")
            append_log(folder, verdict_barriere.summary())
            resultat.etapes_faites.append(BARRIERE)
    else:
        append_log(folder, "etape barriere : impossible, aucun resume de benchmark")

    # --- Analyse multivariee ------------------------------------------------
    # Sur les vraies donnees l'ACP densifie 5 935 x 20 929 : MemoryError est
    # attendue. Apres une heure de benchmark, elle ne doit pas couter la fiche.
    try:
        figure, contexte, mutations = _analyse(config, folder)
    except Exception as exc:  # noqa: BLE001
        append_log(folder, f"etape acp : abandonnee, {type(exc).__name__}: {exc}")
        figure, contexte, mutations = None, None, None
    if figure is not None:
        resultat.etapes_faites.append(ACP)
    else:
        resultat.etapes_sautees.append(f"{ACP} (voir le journal)")

    # --- Fiche --------------------------------------------------------------
    candidat = resultat.candidate
    if candidat is None:
        artefact = reports_dir / "candidate.joblib"
        candidat = load_candidate(artefact) if artefact.is_file() else None
    table = (
        table_depuis_subgroups(candidat.subgroups)
        if candidat is not None
        else table_depuis_subgroups(pd.DataFrame())
    )
    folder.fiche_path.write_text(
        rendre_fiche(
            config,
            resultat,
            resultat.ecart_baseline,
            table,
            lire_note(config_path),
            figure_acp=figure.relative_to(folder.path) if figure is not None else None,
            candidat=candidat is not None,
            contexte=contexte,
            mutations=mutations,
        ),
        encoding="utf-8",
    )
    append_log(folder, f"etape fiche : ecrite dans {folder.fiche_path}")
    resultat.etapes_faites.append(FICHE)

    # Les empreintes d'avant decrivaient l'etat d'avant le decoupage : le
    # fichier de tracabilite serait faux des que la chaine produit quelque chose.
    ecrire_empreintes(folder.path, config, moment="apres")

    return resultat


def _analyse(
    config: AppConfig, folder: RunFolder
) -> tuple[Path | None, Contexte | None, pd.DataFrame | None]:
    """Lit le parquet une seule fois : carte, contexte et mutations en sortent.

    Jamais sautee : la figure vit dans le dossier d'execution, qui est neuf a
    chaque fois. Le parquet fait 31 Mo, alors tout ce qui s'en deduit se
    calcule dans la foulee plutot qu'en le relisant.
    """
    chemin = folder.figures_dir / "acp.png"
    try:
        frame = pd.read_parquet(config.paths.processed)
    except (OSError, ValueError) as exc:
        append_log(folder, f"etape acp : donnees illisibles, {exc}")
        return None, None, None
    contexte = decrire_jeu(frame, config.target, config.groups_column)
    mutations = association_mutations(frame, config.target)
    append_log(
        folder,
        f"etape contexte : {contexte.n_souches} souches, "
        f"{contexte.n_resistantes} resistantes, {contexte.n_lignees} lignees",
    )
    try:
        resultat = acp_par_lignee(frame, config.groups_column, target=config.target)
        ecrire_figure_acp(resultat, chemin)
    except (ValueError, KeyError) as exc:
        append_log(folder, f"etape acp : figure impossible, {exc}")
        return None, contexte, mutations
    append_log(folder, "etape acp : figure ecrite")
    return chemin, contexte, mutations
