---
title: Résistance aux antibiotiques — E. coli
emoji: 🧬
colorFrom: indigo
colorTo: green
sdk: streamlit
sdk_version: 1.68.0
app_file: app.py
pinned: false
license: mit
---

Démo du projet : prédiction de la résistance d'*E. coli* à la ciprofloxacine à
partir du génome. La page est en lecture seule — elle affiche ce que le
benchmark a produit (métriques de test, lignées, SHAP) et laisse essayer le
modèle sur un isolat fictif. Mêmes couleurs que la présentation Quarto
(`research/slides/custom.scss`), via `.streamlit/config.toml`.

## Déployer

Depuis la racine du dépôt, une fois `amr benchmark` passé (il écrit
`reports/candidate.joblib`) :

```bash
hf auth login
hf repo create <user>/amr-ciprofloxacine --repo-type space --space_sdk streamlit
hf upload <user>/amr-ciprofloxacine space/ . --repo-type space
hf upload <user>/amr-ciprofloxacine src src --repo-type space
hf upload <user>/amr-ciprofloxacine .streamlit .streamlit --repo-type space
hf upload <user>/amr-ciprofloxacine configs configs --repo-type space
hf upload <user>/amr-ciprofloxacine reports/candidate.joblib reports/candidate.joblib --repo-type space
```

`candidate.joblib` (~4 Mo) porte le modèle, son calibrateur, son seuil et ses
métriques : c'est le seul artefact nécessaire. **Aucune donnée patient n'est
uploadée** — les splits restent locaux, donc les sections qui les lisent
(explication locale SHAP) ne s'affichent pas dans la Space.
