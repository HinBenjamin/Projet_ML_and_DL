# AMR Intelligence Platform — Backlog maître

> **For agentic workers:** Ce document est le backlog ordonné du projet.
> Chaque phase est un plan exécutable à part entière. Le plan détaillé
> (étapes TDD à cocher, fichiers, signatures, tests) de la **Phase 1** est dans
> `docs/superpowers/plans/2026-12-21-phase-1-fondations.md`. Les plans détaillés
> des phases 2 à 7 se rédigent au début de chaque phase à partir des tâches
> ci-dessous.

**Goal:** Transformer le dépôt de recherche en plateforme MLOps testée :
benchmark reproductible (6 familles), évaluation et calibration, SHAP, GWAS,
MLflow Registry avec gate, API FastAPI versionnée, dashboard, monitoring/drift
et réentraînement documenté, pour la ciprofloxacine.

**Architecture:** Encapsulation progressive (approche A). Les notebooks restent
la référence scientifique. Le code est extrait dans `src/amr/` phase par phase,
chaque phase livrant du logiciel testé. Les données versionnées et les splits
existants sont réutilisés ; aucune nouvelle donnée, aucun refactor du modèle
existant en dehors des 6 familles du benchmark.

**Tech Stack:** Python 3.11, uv, pandas, pyarrow, pandera, pydantic v2,
scikit-learn, xgboost, PyTorch, shap, scipy, matplotlib, MLflow 3, FastAPI,
Streamlit, typer, pytest, hypothesis, ruff, mypy, Docker, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-21-amr-intelligence-platform-design.md`

## Global Constraints

- Python 3.11, `uv`, `pyproject.toml` à la racine, layout `src/amr/`.
- Ne pas modifier les notebooks ni les données existantes. Seul ajout autorisé
  dans `data/` : `data/splits_snp_3way/metadata_{train,val,test}.parquet`.
- Le test (`X_test`, `y_test`) ne sert jamais à choisir un modèle, un seuil, une
  calibration ou une promotion. Il est évalué une seule fois par candidat.
- SHAP uniquement sur la validation.
- Gate calculé sur les plis externes de la CV imbriquée (seuil et calibrateur
  ajustés sur un split interne par pli).
- Candidat final = un seul modèle ré-entraîné sur le train seul, `final_seed: 42` ;
  artefact = modèle + calibrateur + seuil + `feature_schema`.
- Familles déterministes (`lasso`, `pca_lr`, `pls_lr`) : 1 fit par pli.
  Familles stochastiques (`random_forest`, `xgboost`, `mlp`) : 3 seeds.
- MLflow : aliases `staging` (dernier candidat) et `production` (promu), jamais
  de stages.
- Modèle enregistré : `ciprofloxacin-resistance`. Expérience : `amr-ciprofloxacin`.
- Code et messages de commit en anglais ; docs et README final en anglais
  (le plan reste en français).
- Toute dépendance ajoutée est déclarée dans `pyproject.toml`. `ruff` et `mypy`
  passent sur le code touché. Tests lents marqués `@pytest.mark.slow`.

## Review Focus

- Un groupe MLST (`mlst_group`, `unknown` → `sra`) ne traverse jamais deux
  plis ni deux splits — testé dans P1.2 et P2.2.
- Entrée API invalide : feature inconnue, doublon, antibiotique non supporté →
  erreur claire (422), jamais de vecteur biaisé silencieusement — testé P4.1/P4.3.
- Probabilités dégénérées : une seule classe dans un pli, un bootstrap ou un
  groupe → erreur claire ou exclusion documentée, jamais de NaN — testé P1.4/P1.6.
- Registre vide ou alias `production` absent → l'API refuse de démarrer avec un
  message clair — testé P4.2.
- Splits sans `metadata_*.parquet` (clone frais) → message d'erreur explicite
  avec la commande de régénération — testé P1.3.

---

## Ordre des phases et correspondance avec les 12 semaines

| Phase | Contenu | Semaines (pitch) |
|---|---|---|
| 1. Fondations | package, config, données, splits, métriques, calibration, bootstrap, SHAP, GWAS | 1–2 |
| 2. Benchmark & tracking | 6 familles, CV imbriquée, candidat, MLflow, CLI, tests lents | 3–6 |
| 3. Registry & gate | gate, promotion, réentraînement documenté, lineage | 7–9 |
| 4. Serving API & Docker | contrat d'entrée, bundle production, endpoints, logs, Docker | 3–4 puis 10 |
| 5. Monitoring & drift | PSI/KS, rapport exportable | 11 |
| 6. Dashboard | Streamlit : benchmark, calibration, SHAP, prédiction | 11–12 |
| 7. CI, docs, README EN | qualité, CI, docs MLOps, OpenAPI, README, démo | 12 |

---

## Phase 1 — Fondations (semaines 1–2)

Plan détaillé : `docs/superpowers/plans/2026-12-21-phase-1-fondations.md`
(couvre 6.2, 6.4, 6.5, 6.11, 6.13 du design).

### P1.1 — Packaging, config Pydantic, YAML cipro
- **Fichiers** : `pyproject.toml`, `src/amr/__init__.py`, `src/amr/config.py`,
  `configs/ciprofloxacin.yaml`, `tests/test_config.py`
- **Contenu** : projet `amr-intelligence` (Python ≥ 3.11, entry point `amr`,
  dépendances déclarées, groupes dev, ruff/mypy/pytest configurés) ; modèles
  Pydantic v2 `AppConfig` (extra=forbid) pour data, benchmark, models, gate,
  calibration, registry, serving, drift ; `load_config(path)` ; valeurs
  initiales issues du notebook/README (seeds `[42, 43, 44]`, `final_seed: 42`,
  `n_splits: 5`, `inner_val_fraction: 0.15`, Lasso `C: 0.05`, PCA 50, PLS 10,
  gate 0,90 / 0,10 / 0,85, seuil drift PSI 0,2).
- **Acceptation** : `uv sync` ok ; `uv run pytest tests/test_config.py` vert ;
  config invalide rejetée (clé inconnue, `n_splits < 2`, fraction hors ]0,1[).
- **Commit** : `chore: bootstrap uv package and central ciprofloxacin config`

### P1.2 — Scripts de splits dans le package + métadonnées
- **Fichiers** : `src/amr/data/make_splits.py`, `src/amr/data/make_3way_splits_all_snp.py`,
  `src/amr/data/add_qrdr_snps.py`, `data/splits_snp_3way/metadata_{train,val,test}.parquet`,
  `tests/test_splits.py` ; suppression des scripts déplacés de `src/`.
- **Contenu** : déplacer les 3 scripts dans le package (même logique), exposer
  `group_labels(meta)` et `main()` ; exécuter le générateur cipro et vérifier
  que X/y régénérés sont identiques aux fichiers commités ; committer les
  `metadata_*.parquet` (mlst_group, fold_3way, split).
- **Acceptation** : tests verts ; aucun groupe MLST dans deux splits ; compteurs
  4 074 / 932 / 929 et positifs 975 / 156 / 154.
- **Commit** : `refactor(data): move split scripts into package and commit split metadata`

### P1.3 — Chargement, validation Pandera, hashes
- **Fichiers** : `src/amr/data/{__init__,schemas,loader,hashing}.py`, `tests/test_data.py`
- **Contenu** : `load_splits(config) -> Splits` (`SplitData(X, y, groups)` ×
  train/val/test) ; validation Pandera (features binaires sans NaN, labels
  binaires, metadata) ; `sha256_file`, `splits_hash`.
- **Acceptation** : tests réels (tailles, colonnes, groupes) ; valeurs invalides
  rejetées ; metadata absente → erreur explicite avec commande de régénération ;
  hashes stables.
- **Commit** : `feat(data): load, validate and hash ciprofloxacin splits`

### P1.4 — Métriques binaires et seuil F1
- **Fichiers** : `src/amr/evaluation/{__init__,metrics}.py`, `tests/test_metrics.py`
- **Contenu** : `binary_metrics(y_true, proba, threshold=0.5)` → accuracy,
  balanced_accuracy, precision, recall, specificity, f1, roc_auc, pr_auc, brier,
  threshold ; `best_threshold(y_true, proba)` (F1 max, comme le notebook).
- **Acceptation** : matrices de confusion connues vérifiées ; une seule classe
  → `ValueError` ; tests verts.
- **Commit** : `feat(eval): add binary metrics and F1 threshold selection`

### P1.5 — Calibration Platt / isotonic
- **Fichiers** : `src/amr/evaluation/calibration.py`, `tests/test_calibration.py`
- **Contenu** : `ProbabilityCalibrator(method)` (fit/transform sur probabilités),
  `select_calibrator(y, proba, methods)` (meilleur Brier), `reliability_curve_data`.
- **Acceptation** : sorties dans [0,1] ; Brier amélioré sur scores surconfiants
  synthétiques ; sérialisation joblib relue ; une seule classe rejetée.
- **Commit** : `feat(eval): add Platt and isotonic calibration selection`

### P1.6 — Bootstrap et sous-groupes
- **Fichiers** : `src/amr/evaluation/bootstrap.py`, `src/amr/evaluation/subgroups.py`, tests
- **Contenu** : `bootstrap_ci(y_true, proba, metric_fn, n_resamples=1000, alpha=0.05, seed=42)` ;
  `subgroup_metrics(y_true, proba, groups, threshold, min_size=30)`.
- **Acceptation** : IC reproductibles, tirages dégénérés exclus ; groupes < 30
  exclus ; tests verts.
- **Commit** : `feat(eval): add bootstrap confidence intervals and subgroup metrics`

### P1.7 — SHAP global et local
- **Fichiers** : `src/amr/explain/{__init__,shap_explainer}.py`, `tests/test_explain.py`
- **Contenu** : `explain_global(model, X_val, max_samples=1000, seed=42)` ;
  `explain_local(model, x_row, background, top_k=10)` ; TreeExplainer pour les
  arbres, coefficients équivalents en espace original pour les pipelines
  linéaires (Lasso, PCA+LR, PLS+LR) ; `UnsupportedExplainerError` pour le MLP.
- **Acceptation** : additivité SHAP + base ≈ marge du modèle ; top-N trié ;
  MLP refusé explicitement ; tests verts.
- **Commit** : `feat(explain): add global and local SHAP explanations`

### P1.8 — GWAS sur le train
- **Fichiers** : `src/amr/gwas/{__init__,association,report}.py`, `tests/test_gwas.py`
- **Contenu** : `run_gwas(X_train, y_train)` (chi², Fisher si cellule attendue
  < 5, odds ratio, p brute, q BH, p Bonferroni) ; `write_gwas_report` (CSV,
  Manhattan PNG, `top20.md` avec limite de confusion par lignage).
- **Acceptation** : table 2×2 connue retrouvée ; valeurs BH vérifiées ;
  rapport généré ; une seule classe rejetée.
- **Commit** : `feat(gwas): add train-only association report`

---

## Phase 2 — Modèles, benchmark, MLflow, candidat (semaines 3–6)

Couvre 6.3, 6.4, 6.5, 6.11 (tests lents), CLI de base.

### P2.1 — Six familles de modèles
- **Fichiers** : `src/amr/models/{__init__,factories,mlp}.py`, `tests/test_models.py`
- **Contenu** : `make_model(family, params, seed)` pour `lasso`, `pca_lr`,
  `pls_lr`, `random_forest`, `xgboost`, `mlp` ; `TorchMLPClassifier` wrapper
  sklearn (512-128-32, BatchNorm, ReLU, Dropout 0.3/0.2, BCEWithLogitsLoss avec
  `pos_weight = n_neg/n_pos`, AdamW lr 1e-3 wd 1e-4, batch 64, ≤ 200 époques,
  early stopping patience 15 sur PR-AUC du split fourni, restauration du
  meilleur état). `STOCHASTIC_FAMILIES = {"random_forest", "xgboost", "mlp"}`.
- **Acceptation** : chaque famille fit/predict_proba sur données synthétiques ;
  probabilités ∈ [0,1] ; familles déterministes identiques entre seeds ; tests
  d'additivité SHAP pour PCA+LR et PLS+LR.
- **Commit** : `feat(models): add six benchmark model families`

### P2.2 — Validation croisée imbriquée groupée
- **Fichiers** : `src/amr/benchmark/{__init__,cv}.py`, `tests/test_cv.py`
- **Contenu** : `run_benchmark(config, splits) -> BenchmarkResult` : 5 plis
  externes groupés sur train ; dans chaque pli, split interne groupé 15 % pour
  seuil F1 + calibrateur + early stopping MLP ; métriques par pli externe ;
  seeds uniquement pour les familles stochastiques ; moyenne ± écart-type.
- **Acceptation** : aucune fuite de groupe ; seuil/calibrateur ajustés sur le
  split interne uniquement ; familles déterministes non répétées ; 12 couples
  (famille, seed) ; tests verts.
- **Commit** : `feat(benchmark): add nested grouped cross-validation runner`

### P2.3 — Candidat final et artefact déployable
- **Fichiers** : `src/amr/benchmark/candidate.py`, `tests/test_candidate.py`
- **Contenu** : `select_winner` (PR-AUC moyenne CV max) ; `train_candidate` :
  refit train seul, `final_seed` ; seuil + calibration Platt/isotonic sur la
  validation officielle (meilleur Brier) ; évaluation test unique (métriques,
  IC bootstrap, sous-groupes ≥ 30, SHAP global sur validation) ; artefact
  sérialisé `model.joblib` (modèle, calibrateur, seuil, `feature_schema`).
- **Acceptation** : le fit ne voit ni val ni test ; test évalué une seule fois ;
  artefact relu → prédictions identiques ; `feature_schema` = colonnes X dans
  l'ordre ; tests verts.
- **Commit** : `feat(benchmark): add final candidate training and artifact`

### P2.4 — MLflow tracking, registre, lineage
- **Fichiers** : `src/amr/registry/{__init__,tracking,mlflow_utils}.py`, `tests/test_tracking.py`
- **Contenu** : run parent benchmark (tags git_sha, config_hash, dataset_sha256,
  split_sha256, artefact config YAML, gagnant) ; un run enfant par (famille,
  seed) ; run candidat (tag `role=candidate`, lien benchmark, métriques
  val/test, artefacts) ; une version de `ciprofloxacin-resistance` par candidat
  avec alias `staging`.
- **Acceptation** : registre MLflow local temporaire → runs/tags/métriques
  conformes ; alias `staging` déplacé sur le dernier candidat ; tests verts.
- **Commit** : `feat(registry): log benchmark runs and register candidates in MLflow`

### P2.5 — CLI de base + tests lents
- **Fichiers** : `src/amr/cli.py` (typer : `validate-data`, `benchmark`,
  `gwas-report`), `pyproject.toml` (`[project.scripts] amr`), `tests/test_cli.py`,
  `tests/slow/test_regression.py`
- **Contenu** : commandes branchées sur config cipro ; `validate-data` valide
  les splits configurés (compteurs, prévalences, hashes) et accepte
  `--input <fichier.csv|parquet>` pour valider un tableau de features importé
  (schéma Pandera) avec rapport écrit dans `reports/validation.md` ; tests
  lents : intégrité des splits + prévalences README ; XGBoost chemin notebook
  (défauts, seed 42, seuil F1 validation) → PR-AUC test 0,951 ± 0,01.
- **Acceptation** : commandes fonctionnelles ; `uv run pytest -m slow` vert ;
  `uv run pytest -m "not slow"` rapide et vert en CI.
- **Commit** : `feat(cli): add validate-data, benchmark and gwas-report commands`

---

## Phase 3 — Gate, promotion, réentraînement (semaines 7–9)

Couvre 6.6 et 6.10.

### P3.1 — Gate d'évaluation
- **Fichiers** : `src/amr/registry/gate.py`, `tests/test_gate.py`
- **Contenu** : `evaluate_gate(cv_metrics, gate_cfg) -> GateResult(passed, checks)` :
  PR-AUC CV ≥ 0,90, Brier calibré CV ≤ 0,10, rappel CV au seuil F1 ≥ 0,85.
- **Acceptation** : cas limites aux bornes, raisons d'échec lisibles ; tests verts.
- **Commit** : `feat(registry): add evaluation gate`

### P3.2 — Promotion
- **Fichiers** : `src/amr/registry/promote.py`, `src/amr/cli.py` (`promote`), `tests/test_promote.py`
- **Contenu** : `promote_candidate(run_id, config)` : vérifie tag candidat +
  gate, refuse sinon (alias inchangé), déplace `production` sur la version du
  run ; ancienne version conservée.
- **Acceptation** : promotion ok, refus explicite, version précédente toujours
  accessible par numéro ; tests verts.
- **Commit** : `feat(registry): promote gated candidate to production`

### P3.3 — Réentraînement orchestré
- **Fichiers** : `src/amr/registry/retrain.py`, `cli.py` (`retrain`), `tests/test_retrain.py`
- **Contenu** : validate → benchmark → candidat → gate → promotion si ok ;
  résumé (run ids, version, promu oui/non).
- **Acceptation** : test avec petites données factices + tracker local :
  promotion seulement si gate ok ; sinon le candidat reste `staging`.
- **Commit** : `feat(registry): add documented retraining orchestrator`

---

## Phase 4 — API de serving versionnée + Docker (semaines 3–4 puis 10)

Couvre 6.7, 6.9 (logs et /metrics), 6.12.

### P4.1 — Contrat d'entrée et feature schema
- **Fichiers** : `src/amr/serving/{__init__,schemas}.py`, `tests/test_serving_contract.py`
- **Contenu** : Pydantic v2 `PredictRequest`, `PredictResponse`, `ModelInfo`,
  `ExplainRequest`, `ExplainResponse` ; `features_to_vector(features, feature_schema)`
  sparse → vecteur binaire.
- **Acceptation** : feature inconnue, doublon ou antibiotique non supporté → 422 ;
  vecteur exact ; liste vide acceptée (tout à 0).
- **Commit** : `feat(serving): add strict prediction contract and feature schema mapping`

### P4.2 — Chargement du bundle production
- **Fichiers** : `src/amr/serving/bundle.py`, `tests/test_bundle_loader.py`
- **Contenu** : `load_production_bundle(config)` via alias `production` ;
  expose modèle, calibrateur, seuil, `feature_schema`, version, run_id, métriques.
- **Acceptation** : registre local avec candidat promu ; alias absent ou registre
  vide → erreur explicite ; tests verts.
- **Commit** : `feat(serving): load production model bundle from MLflow registry`

### P4.3 — `/predict`, logs structurés, JSONL prédictions
- **Fichiers** : `src/amr/serving/app.py`, `src/amr/monitoring/{__init__,logging,prediction_log}.py`, `tests/test_api_predict.py`
- **Contenu** : `POST /predict` (probabilité, label, seuil, model {name,version,alias}) ;
  logs JSON par requête (request_id, endpoint, latence, statut, version) ;
  append JSONL `logs/predictions.jsonl`.
- **Acceptation** : TestClient : prédiction correcte, 422 sur entrée invalide,
  JSONL et logs contiennent la version du modèle ; tests verts.
- **Commit** : `feat(api): add /predict with structured logging`

### P4.4 — `/explain`
- **Fichiers** : `src/amr/serving/app.py`, `tests/test_api_explain.py`
- **Contenu** : `POST /explain` (top_k SHAP local) ; 501 si modèle sans
  explicateur (MLP).
- **Acceptation** : réponse triée et cohérente avec `explain_local` ; 501 MLP ;
  422 entrée invalide ; tests verts.
- **Commit** : `feat(api): add /explain endpoint`

### P4.5 — Autres endpoints
- **Fichiers** : `src/amr/serving/app.py`, `src/amr/monitoring/metrics.py`, `tests/test_api_endpoints.py`
- **Contenu** : `/models/current`, `/experiments`, `/benchmark` (sous-processus,
  202 `run_id`, 409 si déjà en cours), `/metrics` (compteurs, latences p50/p95
  par endpoint), `/health`.
- **Acceptation** : API ne démarre pas sans modèle production ; 202 puis 409
  (sous-processus mocké) ; `/metrics` compte requêtes, erreurs et latences ;
  tests verts.
- **Commit** : `feat(api): add model, experiments, benchmark and metrics endpoints`

### P4.6 — CLI `serve` + Docker local
- **Fichiers** : `src/amr/cli.py` (`serve`), `Dockerfile`, `docker-compose.yml`,
  `.dockerignore`, `tests/test_cli_serve.py`
- **Contenu** : `amr serve` (uvicorn) ; image API Python 3.11 via uv ; compose :
  `mlflow` (SQLite + volume partagé), `api`, `dashboard`.
- **Acceptation** : parsing CLI testé ; `docker compose config` valide ;
  `docker build` passe (si Docker disponible).
- **Commit** : `chore(deploy): add serving CLI, Dockerfile and local compose stack`

---

## Phase 5 — Monitoring & drift (semaine 11)

Couvre 6.9 (drift).

### P5.1 — PSI et KS
- **Fichiers** : `src/amr/monitoring/drift.py`, `tests/test_drift.py`
- **Contenu** : `psi_binary(ref_rate, cur_rate)`, `ks_statistic`, `compute_drift`
  (features importantes, seuil PSI config).
- **Acceptation** : PSI = 0 si distributions identiques, > 0,2 si décalage fort ;
  récent vide → erreur claire ; tests verts.
- **Commit** : `feat(monitoring): add PSI and KS drift detection`

### P5.2 — Rapport de drift + CLI
- **Fichiers** : `src/amr/monitoring/drift.py`, `cli.py` (`drift-report`), `tests/test_drift_report.py`
- **Contenu** : lit `logs/predictions.jsonl` + référence d'entraînement ; écrit
  `reports/drift/report.html` et `report.json` (tableau PSI/KS, alerte).
- **Acceptation** : fichiers créés, JSON conforme, test avec log synthétique ;
  tests verts.
- **Commit** : `feat(monitoring): add exportable drift report`

---

## Phase 6 — Dashboard (semaines 11–12)

Couvre 6.8.

### P6.1 — Application Streamlit
- **Fichiers** : `src/amr/dashboard/{__init__,app}.py`, `cli.py` (`dashboard`), `tests/test_dashboard_data.py`
- **Contenu** : lit MLflow + artefacts du candidat ; vues : comparaison des
  modèles, courbes de calibration, SHAP global, exploration d'une prédiction ;
  filtres modèle, seed, lignage ; réutilise les modules existants.
- **Acceptation** : fonctions de préparation testées ; l'app démarre (smoke) ;
  tests verts.
- **Commit** : `feat(dashboard): add Streamlit dashboard`

---

## Phase 7 — CI, docs, README EN, démo (semaine 12)

Couvre 6.11 (CI), 6.12 (docs), section 3 « README EN ».

### P7.1 — Qualité et CI
- **Fichiers** : `.github/workflows/ci.yml`, `pyproject.toml`, `.gitignore`
- **Contenu** : CI lint + mypy + pytest rapide + docker build ; ignorer
  `reports/`, `logs/`, `mlruns/`, `*.db`.
- **Acceptation** : `uv run ruff check src tests`, `uv run mypy src`, tests
  rapides verts localement ; workflow valide.
- **Commit** : `ci: add lint, type-check, fast tests and docker build workflow`

### P7.2 — Docs MLOps + OpenAPI
- **Fichiers** : `docs/architecture.md`, `docs/mlops.md`, `docs/retraining.md`, `docs/openapi.json`
- **Contenu** : architecture, lineage dataset → run → modèle → prédiction, gate,
  déclencheurs de réentraînement, OpenAPI exporté depuis l'app.
- **Acceptation** : docs cohérentes avec le code ; OpenAPI régénérable.
- **Commit** : `docs: document MLOps architecture and retraining procedure`

### P7.3 — README en anglais
- **Fichiers** : `README.md`
- **Contenu** : réécriture EN : pitch, résultats scientifiques existants,
  architecture plateforme, quickstart (uv, MLflow, benchmark, promote, serve,
  dashboard, drift), structure du dépôt, limites. Chiffres repris du README
  actuel + benchmark final, jamais inventés.
- **Acceptation** : commandes du README exécutables ; tests et démo cohérents.
- **Commit** : `docs: rewrite README in English for the platform`

### P7.4 — Démo de bout en bout
- **Fichiers** : `docs/demo.md` (ou section README), `reports/` non versionné
- **Contenu** : benchmark complet, inspection MLflow, promotion, API
  `/predict` + `/explain`, `drift-report`, script/captures de démo.
- **Acceptation** : parcours complet reproductible ; run candidat promu ;
  scores réels reportés.
- **Commit** : `docs: add end-to-end demo walkthrough`
