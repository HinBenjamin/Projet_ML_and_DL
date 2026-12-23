# AMR Intelligence Platform — document de conception

- **Date** : 2026-12-21
- **Statut** : proposé (en attente d'approbation)
- **Approche retenue** : A — encapsulation progressive
- **Périmètre initial** : ciprofloxacine uniquement

## 1. Intention

Transformer le dépôt de recherche `Projet_ML_and_DL` en une plateforme MLOps
utilisable par une équipe : données validées et versionnées, benchmark
reproductible, évaluation rigoureuse, explicabilité, API versionnée, suivi des
expériences, promotion contrôlée des modèles, monitoring et réentraînement
documenté.

Le but n'est **pas** d'améliorer le modèle ni d'ajouter des données. Le but est
la crédibilité technique : un pipeline qu'un collègue peut reprendre, tester et
déployer localement.

## 2. Point de départ (constaté dans le dépôt)

- `src/` : 4 scripts, 1 264 lignes. `pipeline.py` entraîne XGBoost + Lasso sur le
  jeu générique 48 antibiotiques (34 744 features), choisit modèle et seuil sur
  la validation, calcule SHAP **sur le test** (à corriger), sauvegarde en
  `.joblib`.
- `notebooks/` : `ciprofloxacine_exploration.ipynb` (référence : Lasso, Random
  Forest, XGBoost, MLP ; test PR-AUC 0,951 pour XGBoost) et
  `all_antibiotic.ipynb`.
- **Deux jeux cipro coexistent** :
  - le jeu **dédié** : `data/processed/ecoli_ciprofloxacin_snp.parquet`
    (5 935 × 20 929), splits `data/splits_snp_3way/` — c'est le cas d'étude du
    README, avec les 4 modèles comparés ;
  - le jeu **générique** : `data/processed/ecoli_all_snp.parquet`
    (6 949 × 34 744), splits `data/splits_all_snp_3way/` — utilisé par
    `pipeline.py`, 48 antibiotiques.
- Les splits cipro committés contiennent `X_*.parquet` et `y_*.parquet`, mais
  pas les groupes MLST (`metadata_*.parquet` n'est pas committé). Le script
  `make_3way_splits_snp.py` (seed 42) les régénère de façon déterministe.
- Les données sont déjà versionnées dans git (CSV via Git LFS, parquet en
  clair). Pas de `pyproject.toml`, pas de tests, pas d'API, pas de MLflow, pas
  de Docker.

## 3. Buts, non-buts, anti-buts

**Buts**

- Un package Python installable, testé, avec une config centralisée.
- Un benchmark reproductible des 6 familles de modèles (Lasso, PCA + régression
  logistique, PLS + régression logistique, Random Forest, XGBoost, MLP),
  multi-seeds, avec validation croisée groupée par lignage.
- Une analyse d'association type GWAS sur le train : tests chi²/Fisher par
  feature, correction FDR, rapport avec Manhattan plot.
- Une évaluation complète : PR-AUC, ROC-AUC, F1, précision, rappel,
  spécificité, Brier, courbe de fiabilité, calibration Platt/isotonic,
  intervalles de confiance bootstrap, analyse par lignage.
- SHAP global et local sur un jeu de validation dédié, jamais sur le test.
- MLflow Tracking + Model Registry avec aliases `staging` / `production` et un
  gate objectif.
- Une API FastAPI versionnée qui charge l'alias `production`.
- Un dashboard Streamlit.
- Monitoring : logs JSON structurés, `/metrics`, drift PSI/KS exportable.
- Réentraînement manuel documenté.
- README en anglais, docs MLOps, Docker local, CI GitHub Actions.

**Non-buts (exclus)**

- Refonte des modèles existants ou des features ; on ajoute seulement PCA,
  PLS et l'analyse GWAS. Pas de nouveaux jeux de données.
- RAG, frontend complexe, multi-tenant.
- Kubernetes, feature store, Airflow, cloud payant, serveur
  Prometheus/Grafana, auto-retraining.
- Authentification multi-utilisateur (démo locale).
- Servir plusieurs antibiotiques au départ.

**Anti-buts** (signes que le projet a échoué même s'il « marche »)

- Un README qui annonce une brique qui n'existe pas.
- Utiliser le test pour choisir un modèle, un seuil, une calibration ou une
  promotion.
- Promouvoir un modèle sans passer le gate.
- Ajouter des abstractions ou des options non demandées.

## 4. Décisions déjà prises (en conversation)

- **Approche A** : encapsulation progressive. Les notebooks restent la
  référence scientifique ; le code est extrait en package phase par phase ; les
  scores validés du README servent de tests de non-régression.
- **Périmètre** : la plateforme sert la ciprofloxacine seule au départ. Le champ
  `antibiotic` existe dans l'API pour ajouter plus tard les 9 antibiotiques du
  critère strict.
- **Jeu de référence** : le jeu cipro dédié (20 929 features), car c'est le cas
  d'étude documenté avec les 4 modèles. Le jeu générique 48 ATB reste pour
  l'extension future (non servi).
- **Pas de DVC** : les données restent dans git/LFS. Le lineage passe par des
  hashes SHA-256 du dataset et des splits, loggés dans MLflow.
- **MLflow 3** : aliases `staging` / `production`, pas de stages (retirés de
  MLflow 3).
- **Python 3.11**, `uv`, `pyproject.toml` (le README cite 3.12 : à corriger).
- **Ajouts demandés** : PCA et PLS comme modèles du benchmark, GWAS comme
  analyse séparée sur le train.

## 5. Approches considérées

- **A. Encapsulation progressive — retenue.** On garde les notebooks et les
  résultats. On extrait `src/` en package morceau par morceau. Chaque phase
  livre une tranche qui fonctionne. Les scores du README deviennent des tests
  de non-régression. Les résultats scientifiques sont préservés.
- **B. Réécriture propre — rejetée.** Nouveau package from scratch, notebooks
  archivés. Plus propre, mais il faut refaire et re-vérifier tous les calculs,
  et on peut diverger des scores validés sans savoir pourquoi. Plus long avant
  la première démo.
- **C. Servir vite — rejetée.** Modèle sérialisé + API minimale. Rapide, mais
  sans gate, lineage ni tests : contredit l'objectif affiché.

## 6. Design cible

### 6.1 Arborescence

```text
.
├── pyproject.toml              # uv, Python 3.11, ruff, mypy, pytest
├── Dockerfile                  # image API
├── docker-compose.yml          # mlflow + api + dashboard (local)
├── configs/
│   └── ciprofloxacin.yaml      # données, splits, modèles, benchmark, gate
├── src/amr/
│   ├── config.py               # schémas Pydantic des configs YAML
│   ├── data/                   # chargement, validation Pandera, splits, hashes
│   ├── models/                 # usines Lasso, RF, XGBoost, MLP (interface sklearn)
│   ├── benchmark/              # CV groupée, multi-seeds, métriques, calibration, bootstrap, sous-groupes
│   ├── explain/                # SHAP sur validation, importance
│   ├── gwas/                   # tests d'association sur le train, correction FDR, rapport
│   ├── registry/               # MLflow logging, gate, promotion, aliases
│   ├── serving/                # FastAPI, schémas Pydantic, chargement modèle + feature schema
│   ├── monitoring/             # logs JSON, métriques en mémoire, drift PSI/KS
│   ├── dashboard/              # app Streamlit
│   └── cli.py                  # validate-data, benchmark, promote, gwas-report, serve, dashboard, drift-report, retrain
├── tests/
├── docs/                       # architecture, mlops, retraining, openapi.json
├── data/                       # inchangé
├── notebooks/                  # inchangé, référence scientifique
└── reports/                    # artefacts générés (drift, benchmarks) — non versionnés
```

Les scripts `src/make_3way_splits_*.py` et `src/add_qrdr_snps.py` sont déplacés
dans `src/amr/data/` ; le README est mis à jour en conséquence. `src/pipeline.py`
est remplacé par les modules du package.

### 6.2 Données et validation

- Schémas Pandera pour `X` (colonnes binaires, pas de NaN), `y`, metadata
  (`sra`, `mlst_group`, `split`).
- Commande `amr validate-data` : import CSV/Parquet, validation, rapport.
- Hash SHA-256 des fichiers source et des splits, loggés en tags MLflow
  (`dataset_sha256`, `split_sha256`).
- Les splits existants sont réutilisés tels quels. Les groupes MLST viennent de
  `metadata_{split}.parquet`, régénéré par le module data (script déterministe,
  seed 42). Les indices sont supposés alignés entre X, y et metadata.
- CV groupée pour le benchmark : `StratifiedGroupKFold` à 5 plis sur le train,
  groupé par `mlst_group` (`unknown` = `sra`), stratifié sur `y`. Le test n'est
  jamais vu pendant le benchmark.

### 6.3 Modèles et benchmark

- 6 familles dans `amr.models`, exposant `fit` / `predict_proba` :
  - **Lasso** : `StandardScaler` + `LogisticRegression` L1 ;
  - **PCA + régression logistique** : `StandardScaler` + `PCA(n_components)` +
    `LogisticRegression` (50 composantes par défaut, configurable) ;
  - **PLS + régression logistique (PLS-DA)** : `PLSRegression(n_components)`
    comme transformateur supervisé, puis `LogisticRegression` sur les
    composantes (10 composantes par défaut, configurable) ;
  - **Random Forest** ;
  - **XGBoost** ;
  - **MLP PyTorch** (wrapper sklearn ; architecture et early stopping repris du
    notebook, early stopping sur un split interne groupé du train — voir le
    protocole ci-dessous).
- Hyperparamètres dans `configs/ciprofloxacin.yaml`, valeurs initiales = celles
  du notebook / README.
- **Validation croisée imbriquée sur le train uniquement** :
  - 5 plis externes `StratifiedGroupKFold`, groupés par `mlst_group`
    (`unknown` = `sra`), stratifiés sur `y` ;
  - dans chaque pli externe, un split interne groupé (15 % de la partie
    entraînement du pli) sert à : l'early stopping du MLP, le choix du seuil F1
    et l'ajustement du calibrateur ;
  - le modèle est entraîné sur les 85 % restants puis évalué sur le pli externe
    (jamais vu) avec le seuil et le calibrateur ajustés sur le split interne ;
  - toutes les métriques du pli externe sont donc hors échantillon, y compris
    le Brier calibré et le rappel au seuil.
- **Seeds** : seules les familles stochastiques (Random Forest, XGBoost, MLP)
  sont répétées sur les 3 seeds. Lasso, PCA + LR et PLS + LR sont déterministes :
  un seul entraînement par pli. Total : 3 × 5 + 3 × 3 × 5 = 60 ajustements,
  le même nombre qu'un benchmark naïf à 4 modèles × 3 seeds × 5 plis.
- Chaque couple (famille, seed) logge ses métriques par pli externe puis
  moyenne ± écart-type. Défaut : 3 seeds, 5 plis ; configurable.
- **Sélection du gagnant** : famille avec la PR-AUC moyenne (plis externes ×
  seeds) la plus haute. Le seed du candidat final est fixé dans la config
  (`final_seed: 42`).
- **Candidat final** : un seul modèle ré-entraîné sur le **train seul** (pas la
  validation), famille gagnante, `final_seed` ; early stopping du MLP sur un
  split interne groupé du train, pas sur la validation. Seuil et calibrateurs
  sont ajustés sur la validation officielle ; le calibrateur au meilleur Brier
  est gardé. Modèle + calibrateur + seuil + `feature_schema.json` forment un
  seul artefact déployable.
- **Gate** : calculé sur les métriques hors échantillon de la CV du gagnant
  (moyenne des plis externes × seeds), ni sur la validation ni sur le test.
- **Test final** : évalué une seule fois sur le candidat final ; tous les
  chiffres de test du rapport le précisent. Il ne sert ni au choix du modèle,
  ni au gate.

### 6.4 Évaluation et calibration

- Métriques : PR-AUC (principale), ROC-AUC, F1, précision, rappel,
  spécificité, balanced accuracy, Brier, seuil.
- Calibration : Platt (`sigmoid`) et isotonic. Pendant la CV, ils sont ajustés
  sur le split interne de chaque pli et évalués sur le pli externe. Pour le
  candidat final, ils sont ajustés sur la validation officielle ; celui qui a
  le meilleur Brier est retenu et sauvegardé avec le modèle. Courbe de fiabilité
  en artefact.
- Seuil de décision : F1 maximal, choisi sur le split interne (CV) ou sur la
  validation officielle (candidat final).
- Intervalles de confiance à 95 % par bootstrap (1 000 tirages) sur le test,
  pour le rapport uniquement (pas pour la promotion).
- Analyse par sous-groupes : métriques par lignée sur le test pour les lignées
  d'au moins 30 échantillons ; tableau en artefact.

### 6.5 Explicabilité

- SHAP calculé sur la **validation uniquement** (corrige `pipeline.py`).
  Global : moyenne des |SHAP| (top 50) + beeswarm en artefact. Local : valeurs
  pour un individu.
- Explicateurs : `TreeExplainer` (XGBoost, Random Forest), `LinearExplainer`
  (Lasso, PCA + LR, PLS + LR — transformations linéaires). Un MLP en production
  n'est pas expliqué par `/explain` au départ (réponse 501 avec message clair).
  `shortcut:` à commenter dans le code ; `KernelExplainer` plus tard si
  nécessaire.
- Lecture biologique des variables principales dans la doc (mutations QRDR).

### 6.6 Registry, gate, lineage

- **Organisation MLflow** : expérience `amr-ciprofloxacin`. Un run parent par
  benchmark (tags `git_sha`, `config_hash`, `dataset_sha256`, `split_sha256`,
  artefact config, gagnant de la CV). Un run enfant par couple (famille, seed)
  avec paramètres et métriques par pli externe, moyenne ± écart-type.
- **Run candidat** : après le benchmark, le ré-entraînement final produit un run
  candidat séparé (tag `role=candidate`, lien vers le run benchmark) avec les
  métriques de validation, les métriques de test (une seule fois) et l'artefact
  déployable.
- **Modèle enregistré** : `ciprofloxacin-resistance`. **Une seule version est
  créée par candidat** (pas une par pli ni par seed). Les runs enfants ne
  créent pas de version. L'alias `staging` pointe toujours vers le dernier
  candidat ; l'alias `production` est posé **uniquement** par `amr promote`.
- **Gate** (seuils dans la config), évalué sur les métriques CV hors
  échantillon du gagnant, jamais sur le test :
  - PR-AUC moyenne CV ≥ 0,90 ;
  - Brier calibré CV ≤ 0,10 ;
  - rappel CV au seuil F1 ≥ 0,85.
  Valeurs initiales, ajustées une seule fois après le premier benchmark complet
  et avant toute promotion.
- **Lineage** : chaque run MLflow porte en tags `git_sha`, `config_hash`,
  `dataset_sha256`, `split_sha256`, `seed`. Chaque version de modèle pointe vers
  son run. La réponse de `/predict` inclut le nom, la version et l'alias du
  modèle, et chaque ligne de log de prédiction les contient → dataset → run →
  modèle → prédiction.
- `amr promote --run-id <candidate_run_id>` : vérifie que le run est un candidat
  et que les métriques CV passent le gate, échoue sinon, sinon déplace l'alias
  `production` sur la version de ce run. L'ancienne version reste téléchargeable
  par numéro de version.

### 6.7 API (FastAPI + Pydantic v2)

Le modèle `production` est chargé au démarrage via l'alias ; si absent, le
service échoue avec un message clair.

| Méthode | Endpoint | Contrat |
|---|---|---|
| `POST` | `/predict` | Entrée : `{genome_id?, antibiotic: "ciprofloxacin", features: [noms des features présentes]}`. Sortie : `{antibiotic, probability, label, threshold, model: {name, version, alias}}`. Feature inconnue ou antibiotique non supporté → 422. |
| `POST` | `/explain` | Même entrée + `top_k` → contributions SHAP locales triées (`feature`, `valeur`, `shap`). 501 si le modèle de production n'a pas d'explicateur. |
| `POST` | `/benchmark` | Lance un benchmark en tâche de fond (sous-processus) → 202 `{run_id}`. Un seul benchmark à la fois (409 sinon). Suivi dans MLflow. |
| `GET` | `/models/current` | Version et alias de production, métriques du run, hash du dataset. |
| `GET` | `/experiments` | Liste des runs MLflow (id, modèle, seed, métriques clés, statut). |
| `GET` | `/metrics` | JSON : nombre de requêtes, erreurs, latences p50/p95, par endpoint (compteurs en mémoire). |
| `GET` | `/health` | Statut et version du modèle chargé. |

- Contrat d'entrée : `feature_schema.json` (liste ordonnée des 20 929 features
  + types) sauvegardé avec le modèle, chargé au démarrage, validé strictement
  avant inférence. Encodage sparse → vecteur complet.
- Pas d'authentification (démo locale). CORS limité à localhost pour le
  dashboard.

### 6.8 Dashboard (Streamlit)

- Lit MLflow (SQLite) et les artefacts des runs.
- Vues : comparaison des modèles, courbes de calibration, SHAP global,
  exploration d'une prédiction individuelle.
- Filtres : modèle, seed, lignage.
- Un seul processus, pas de backend propre.

### 6.9 Monitoring et drift

- Logs JSON structurés sur stdout : timestamp, request_id, endpoint, version du
  modèle, latence, statut.
- Les entrées de `/predict` sont aussi écrites dans un JSONL local
  (`logs/predictions.jsonl`) pour le drift.
- `GET /metrics` : compteurs en mémoire, pas de serveur Prometheus.
- `amr drift-report` : compare la distribution des features des prédictions
  récentes à la référence d'entraînement. PSI par feature binaire (proportion)
  + KS. Rapport HTML/JSON dans `reports/drift/`. Seuil d'alerte : PSI > 0,2 sur
  les features importantes (config).

### 6.10 Réentraînement

- `amr retrain` : valide les données → benchmark → gate → promotion si ok.
  Manuel uniquement.
- Déclencheurs documentés dans `docs/retraining.md` : drift PSI > 0,2, baisse
  de performance observée sur de nouveaux labels, nouvelle version des données,
  revue trimestrielle.
- Sans labels en production, le drift des entrées est un signal, pas une
  preuve.

### 6.11 Tests, qualité, CI

- pytest rapide : schémas, métriques, calibration (données synthétiques), gate,
  API (`TestClient` + petit modèle factice), drift, feature schema contract,
  usines PCA/PLS et statistiques GWAS (tables 2×2 connues, correction FDR).
  Hypothesis sur les validateurs et les configs.
- Tests lents (`@pytest.mark.slow`) :
  - intégrité des données : aucun groupe MLST ne traverse deux splits ; tailles
    et prévalences du README (train 4 074 / val 932 / test 929) ;
  - non-régression « chemin notebook » : XGBoost avec les réglages du notebook
    (un seul fit sur le train, seed 42, seuil F1 sur validation, sans
    calibration) → PR-AUC test 0,951 ± 0,01 ;
  - le nouveau protocole (CV imbriquée) n'est pas comparé au 0,951 par un test :
    il change le protocole.
- ruff + mypy.
- GitHub Actions : lint, type-check, pytest rapide, build Docker. Pas de
  benchmark complet en CI.

### 6.12 Déploiement

- `Dockerfile` pour l'API (uv, Python 3.11).
- `docker-compose.yml` : `mlflow` (backend SQLite + volume partagé), `api`,
  `dashboard`. Local uniquement.
- SQLite en dev. Backend Postgres possible par variable d'environnement, non
  testé en CI (`shortcut:` à commenter).

### 6.13 Analyse d'association (GWAS)

- Module `amr.gwas`, commande `amr gwas-report`, sur le **train uniquement**
  (jamais validation ni test).
- Pour chaque feature binaire (20 929) : tableau 2×2 feature × phénotype,
  test du chi² (Fisher exact si une cellule attendue < 5), odds ratio,
  p-value brute.
- Correction des tests multiples : Benjamini-Hochberg (FDR, valeur q) ;
  Bonferroni aussi reporté.
- Sorties dans `reports/gwas/` : tableau CSV trié (`feature`, `odds_ratio`,
  `p_value`, `q_value`), Manhattan plot (PNG), top 20 commenté par rapport aux
  mutations QRDR connues (`gyrA`, `parC`, etc.).
- Limite écrite dans le rapport : association ≠ causalité ; les associations
  sont confondues par le lignage (structure de population), sans correction par
  modèle mixte. C'est un outil d'exploration.
- Pas d'endpoint API ni de vue dashboard dédiés au départ (`shortcut:` à
  commenter) ; le rapport est un fichier consultable.

### 6.14 Laissé au builder

- Noms internes des modules et structure exacte des classes.
- Implémentation de la calibration sur le split interne (manuel ou
  `CalibratedClassifierCV`).
- Découpage exact des tâches du backlog (voir plan).

## 7. Appels faits dans ce document (à vérifier par le demandeur)

- Jeu cipro dédié = référence de service.
- Gate sur les plis externes de la CV imbriquée (seuil et calibrateur ajustés
  sur un split interne par pli), jamais sur la validation ni sur le test.
- Candidat final = un seul ré-entraînement du gagnant sur le train seul, seed
  42 ; pas d'ensemble. L'artefact servi = modèle + calibrateur + seuil +
  feature schema.
- Un seul candidat enregistré par benchmark ; `staging` = dernier candidat ;
  promotion par `--run-id` du run candidat.
- Seuls RF, XGBoost et MLP sont répétés par seed (60 ajustements au total,
  identique à un benchmark 4 modèles × 3 seeds × 5 plis).
- Test lent = chemin notebook (XGBoost 0,951 ± 0,01) + intégrité des splits ;
  le nouveau protocole n'est pas comparé au 0,951.
- `/benchmark` asynchrone (202) via sous-processus.
- MLP non expliqué par `/explain` au départ.
- Python 3.11.
- Pas de DVC (Git LFS + hashes dans MLflow).
- Le test n'est évalué qu'une fois par benchmark final.
- PCA, PLS et GWAS ajoutés au périmètre à la demande du demandeur
  (2026-12-21) : PCA et PLS dans le benchmark, GWAS en analyse séparée sur le
  train.

## 8. Risques

- **Coût de calcul** : 6 familles sur 20 929 features = heures ; la PLS est
  plus lourde que la PCA. Atténuation : familles déterministes non répétées par
  seed (60 ajustements au total), composantes modérées (PCA 50, PLS 10),
  benchmark configurable, métriques loggées au fil de l'eau, CI sur données
  synthétiques.
- **GWAS confondu par le lignage** : des gènes marqueurs de lignée ressortiront
  comme associés. Atténuation : limite écrite dans le rapport, pas
  d'interprétation causale.
- **Écart notebook / `pipeline.py`** : les notebooks contiennent RF et MLP,
  `pipeline.py` non. Atténuation : tests de non-régression sur les scores du
  README.
- **Métadonnées de split absentes** : `mlst_group` n'est pas committé. Le module
  data doit régénérer les splits de façon déterministe ou committer les
  metadata.
