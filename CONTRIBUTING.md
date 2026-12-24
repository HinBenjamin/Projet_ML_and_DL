# Contribuer à Crible

Merci de l'intérêt. Ce document dit comment installer le projet, ce que le code
doit respecter, et comment proposer un changement.

## Installer

Python 3.11 ou plus, et [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/HinBenjamin/Projet_ML_and_DL.git && cd Projet_ML_and_DL
uv sync
uv run amr run --config configs/ciprofloxacin.yaml
```

Les notebooks de `research/` demandent Jupyter et PyTorch, hors du cœur :

```bash
uv sync --group research
```

## Vérifier avant de proposer

Trois commandes, celles que la CI lance :

```bash
uv run ruff check src tests
```

```bash
uv run mypy src
```

```bash
uv run pytest tests -q
```

Les trois doivent passer. Dix tests ont besoin des données versionnées de `data/` ;
les 258 autres tournent sans.

## Ce que le code respecte

- **Un test d'abord.** On écrit le test, on le regarde échouer, puis on écrit le
  code qui le fait passer. Un test qui n'a jamais échoué ne prouve rien.
- **Lignes de 100 caractères**, règles `ruff` `E, F, I, UP, B`.
- **Types vérifiés** : `mypy` passe sur tout `src`, sans exception.
- **Configuration stricte** : les modèles Pydantic refusent les champs inconnus.
  Une faute de frappe dans un YAML doit faire échouer le chargement, pas passer
  inaperçue.
- **Aucune dépendance nouvelle** sans raison forte. Une fonctionnalité qui coûte
  un paquet de deux gigaoctets se discute avant de s'écrire.
- **Le français pour ce que lisent les humains** : messages, journaux, fiche,
  commentaires. L'anglais pour les noms d'API publique déjà en place.

## Ce que le projet refuse d'affirmer

Crible touche à un sujet médical. Deux règles s'appliquent au code comme aux
documents :

- **Aucune affirmation scientifique sans source.** La fiche de suivi ne génère
  aucune phrase sur la biologie : ce qu'elle dit de l'antibiotique vient d'une
  note écrite à la main. Ce qu'elle calcule, elle le présente comme une mesure.
- **Une co-occurrence n'est pas une cause.** Le tableau des mutations compare des
  proportions observées ; il ne conclut pas, et le code le dit explicitement.

Si vous ajoutez du texte affirmant un fait biologique, joignez la référence
(auteurs, année, revue).

## Proposer un changement

1. Une branche depuis `main`.
2. Des commits qui disent *pourquoi*, pas seulement *quoi*.
3. Les trois commandes de vérification passent.
4. Une pull request qui décrit le problème traité.

Pour un changement important, ouvrez d'abord une
[issue](https://github.com/HinBenjamin/Projet_ML_and_DL/issues) : mieux vaut
discuter de l'approche avant d'écrire.

## Signaler un problème

Une issue utile contient : ce que vous attendiez, ce qui s'est passé, et de quoi
le reproduire. Si une exécution a échoué, joignez le `journal.txt` de son dossier
dans `runs/` — il est en texte nu, précisément pour pouvoir être collé ici.
