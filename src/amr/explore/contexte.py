"""Ce que le jeu de données dit de lui-même.

Tout ici est compté dans les données : combien de souches, combien de
résistantes, quelles lignées, quelles mutations vont de pair avec la
résistance. Rien n'est emprunté à la littérature, et rien n'y est conclu.
Ce que l'on sait de l'antibiotique et de l'espèce est une note écrite à la
main, que la fiche recopie sans y toucher.

La table d'association en particulier compare la proportion de résistants
chez les porteurs d'une mutation et chez les autres. C'est une
co-occurrence observée dans ce jeu. Ces mutations sont aussi très
inégalement réparties entre lignées : l'écart ne dit pas qu'elles causent
la résistance.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

PREFIXE_SNP = "SNP_"
COLONNES_ASSOCIATION = ["mutation", "porteurs", "res_porteurs", "res_autres", "ecart"]


@dataclass(frozen=True)
class Contexte:
    """Les faits bruts d'un jeu de données, tous comptés."""

    espece: str | None
    n_espece: int
    n_souches: int
    n_resistantes: int
    n_sensibles: int
    prevalence: float
    n_lignees: int
    plus_grosses_lignees: list[tuple[str, int]]
    n_variables: int
    n_snp: int
    n_pangenome: int
    genes_cibles: list[str]


def _espece(frame: pd.DataFrame) -> tuple[str | None, int]:
    """Le binôme le plus fréquent, ou le nombre d'espèces s'il y en a plusieurs."""
    if "Genome.Name" not in frame.columns:
        return None, 0
    binomes = frame["Genome.Name"].astype(str).str.split().str[:2].str.join(" ")
    effectifs = binomes.value_counts()
    if len(effectifs) > 1:
        return f"{len(effectifs)} espèces", int(effectifs.iloc[0])
    return str(effectifs.index[0]), int(effectifs.iloc[0])


def _gene(colonne: str) -> str:
    """gyrA, depuis SNP_gyrA_Ser83Leu — ou acrR, depuis SNP_acrR_1_His27Tyr."""
    return colonne[len(PREFIXE_SNP) :].split("_")[0]


def decrire_jeu(frame: pd.DataFrame, target: str, groups_column: str) -> Contexte:
    """Compte ce que le jeu contient, sans rien en conclure."""
    espece, n_espece = _espece(frame)
    y = frame[target]
    snp = [c for c in frame.columns if c.startswith(PREFIXE_SNP)]
    metadonnees = {target, groups_column, "sra", "Genome.Name"}
    variables = [c for c in frame.columns if c not in metadonnees]
    effectifs = frame[groups_column].value_counts()
    return Contexte(
        espece=espece,
        n_espece=n_espece,
        n_souches=len(frame),
        n_resistantes=int(y.sum()),
        n_sensibles=int((1 - y).sum()),
        prevalence=float(y.mean()),
        n_lignees=int(frame[groups_column].nunique()),
        plus_grosses_lignees=[(str(n), int(c)) for n, c in effectifs.head(3).items()],
        n_variables=len(variables),
        n_snp=len(snp),
        n_pangenome=len(variables) - len(snp),
        genes_cibles=sorted({_gene(c) for c in snp}),
    )


def association_mutations(
    frame: pd.DataFrame,
    target: str,
    min_porteurs: int = 30,
    maximum: int = 6,
) -> pd.DataFrame:
    """Les mutations dont les porteurs résistent le plus souvent que les autres.

    Une co-occurrence, pas une causalité. Les mutations portées par moins de
    `min_porteurs` souches sont écartées : un pourcentage sur trois isolats
    ne veut rien dire.
    """
    y = frame[target].to_numpy()
    lignes = []
    for colonne in frame.columns:
        if not colonne.startswith(PREFIXE_SNP):
            continue
        porteur = frame[colonne].to_numpy().astype(bool)
        n = int(porteur.sum())
        if n < min_porteurs or n == len(frame):
            continue
        chez_porteurs = float(y[porteur].mean())
        chez_autres = float(y[~porteur].mean())
        lignes.append(
            {
                "mutation": colonne[len(PREFIXE_SNP) :].replace("_", " "),
                "porteurs": n,
                "res_porteurs": chez_porteurs,
                "res_autres": chez_autres,
                "ecart": chez_porteurs - chez_autres,
            }
        )
    if not lignes:
        return pd.DataFrame(columns=COLONNES_ASSOCIATION)
    table = pd.DataFrame(lignes).sort_values("ecart", ascending=False)
    return table.head(maximum).reset_index(drop=True)[COLONNES_ASSOCIATION]
