# Phase 2 — Modèles, benchmark, MLflow, candidat — Plan d'implémentation

> **Pour l'agent :** exécuter tâche par tâche, en TDD, avec un commit par tâche.
> Les specs et le backlog sont dans `docs/superpowers/specs/` et
> `docs/superpowers/plans/2026-12-21-amr-intelligence-platform-backlog.md`.

**Objectif :** six familles de modèles, validation croisée imbriquée groupée sur
le train, candidat final entraîné sans voir validation/test, artefact déployable,
MLflow (runs, tags de lineage, version de modèle, alias `staging`), CLI de base
et tests lents de non-régression.

**Principe non négociable :** le test n'est jamais utilisé pour choisir un
modèle, un seuil, un calibrateur ou le gate. La validation officielle ne sert
qu'au candidat final. SHAP est calculé sur la validation uniquement.

**Hors périmètre (phases 3+)** : gate de promotion, `amr promote`, réentraînement,
API FastAPI, Docker, monitoring, dashboard, CI.

## Interfaces cibles

```text
src/amr/models/__init__.py        # make_model, STOCHASTIC_FAMILIES, FAMILIES, TorchMLPClassifier
src/amr/models/factories.py       # make_model(family, params, seed=42)
src/amr/models/mlp.py             # TorchMLPClassifier (fit/predict_proba sklearn)
src/amr/benchmark/__init__.py     # run_benchmark, BenchmarkResult, select_winner
src/amr/benchmark/cv.py           # CV imbriquée groupée, résultats par pli
src/amr/benchmark/candidate.py    # select_winner, train_candidate, save/load, Candidate
src/amr/registry/__init__.py
src/amr/registry/tracking.py      # log_benchmark, log_candidate
src/amr/registry/mlflow_utils.py  # git_sha, config_hash, tags de lineage
src/amr/cli.py                    # validate-data, benchmark, gwas-report
tests/slow/test_regression.py     # tests marqués slow sur données réelles
```

## Décisions verrouillées

- **Groupes effectifs** : `mlst_group == "unknown"` est remplacé par `sra` dans
  `loader.py` (même règle que `make_splits.group_labels`). Sans ça, tous les
  « unknown » forment un seul groupe géant et la CV groupée est fausse.
- **Familles déterministes** (`lasso`, `pca_lr`, `pls_lr`) : un seul ajustement
  par pli, `make_model` n'utilise pas `seed`. **Stochastiques**
  (`random_forest`, `xgboost`, `mlp`) : un ajustement par seed.
- **PLS + LR** : `PLSRegression.fit_transform` renvoie un tuple
  `(X_scores, Y_scores)` dans sklearn 1.9, ce qui casse `Pipeline`. Sous-classe
  `PLSTransformer(PLSRegression)` qui renvoie seulement `transform(X)` ; elle
  reste `isinstance(..., PLSRegression)` pour SHAP.
- **Lasso** : `LogisticRegression(l1_ratio=1.0, solver="liblinear", ...)`
  (`penalty` est déprécié dans sklearn 1.9).
- **MLP** : wrapper sklearn, `fit(X, y, eval_set=(X_val, y_val))` pour l'early
  stopping sur PR-AUC (patience 15, restauration du meilleur état). Sans
  `eval_set`, split interne stratifié 15 % (usage direct uniquement).
- **Calibrateurs en CV** : dans chaque pli, les deux calibrateurs sont ajustés
  sur le split interne ; le seuil F1 est choisi sur le split interne calibré ;
  les métriques du pli externe sont calculées avec les probabilités calibrées.
  La méthode globale (`sigmoid` ou `isotonic`) est choisie après la CV sur le
  Brier moyen des plis externes de la famille gagnante (jamais sur le test).
- **Candidat final** : le modèle gagnant est ré-entraîné sur le train seul
  (MLP : early stopping sur split interne groupé du train). Le calibrateur de
  la méthode retenue est ajusté sur la validation officielle ; le seuil F1 est
  choisi sur la validation calibrée. Le test est évalué une seule fois.
- **Artefact** : objet `Candidate` sérialisé avec joblib :
  `model`, `calibrator`, `threshold`, `feature_schema` (liste ordonnée des
  colonnes de `X_train`), `family`, `seed`, `calibration_method`, métriques,
  IC bootstrap, sous-groupes, SHAP global, hashes de lineage.
- **MLflow 3.19** : logging du candidat en `pyfunc` (`PythonModel` qui recharge
  l'artefact joblib) avec `registered_model_name` → une version par candidat.
  Alias `staging` posé sur cette version. `production` n'est posé par personne
  en Phase 2.

---

### P2.1 — Six familles de modèles

**Fichiers**
- Créer `src/amr/models/mlp.py`, `src/amr/models/factories.py`,
  `src/amr/models/__init__.py`.
- Créer `tests/test_models.py`.

**Interfaces**
```python
FAMILIES = ("lasso", "pca_lr", "pls_lr", "random_forest", "xgboost", "mlp")
STOCHASTIC_FAMILIES = frozenset({"random_forest", "xgboost", "mlp"})

def make_model(family: str, params: Mapping[str, Any] | None = None, seed: int = 42) -> Any: ...
```
- `lasso` : `StandardScaler` + `LogisticRegression(l1_ratio=1.0,
  solver="liblinear", C=0.05, max_iter=5000)`.
- `pca_lr` : `StandardScaler` + `PCA(n_components=50, random_state=0)` + LR.
- `pls_lr` : `StandardScaler` + `PLSTransformer(n_components=10, scale=False)` + LR.
- `random_forest` : `RandomForestClassifier(random_state=seed, n_jobs=-1)` +
  params éventuels.
- `xgboost` : `XGBClassifier(random_state=seed, n_jobs=-1)` + params éventuels
  (éviter `use_label_encoder`, retiré en xgboost 3).
- `mlp` : `TorchMLPClassifier(random_state=seed, **params)`.
- Famille inconnue → `ValueError`.
- `TorchMLPClassifier` : `hidden_dims` (512, 128, 32), `dropout` (0.3, 0.2, 0.0),
  `lr` 1e-3, `weight_decay` 1e-4, `batch_size` 64, `max_epochs` 200,
  `patience` 15. `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`, `AdamW`,
  `torch.set_num_threads(1)`, graine torch. `predict_proba` renvoie `(n, 2)`.

**Tests (TDD)**
1. Chaque famille s'ajuste et prédit sur 120 lignes × 12 features binaires
   synthétiques ; probabilités finies dans `[0, 1]`, forme `(n, 2)`.
2. Familles déterministes : prédictions identiques entre `seed=42` et `seed=7`.
3. Familles stochastiques : `STOCHASTIC_FAMILIES` contient les 3 bonnes.
4. Famille inconnue → `ValueError`.
5. MLP : `fit(..., eval_set=...)` fonctionne, `predict_proba` avant fit →
   erreur claire.
6. SHAP additivité pour `pca_lr` et `pls_lr` : `linear_shap_values(model, X)`
   somme + base ≈ `model.decision_function(X)`.
7. MLP avec petites dimensions (`hidden_dims=[16, 8]`, `max_epochs=5`,
   `dropout=[0.0, 0.0]`) pour la vitesse des tests.

**Commit** : `feat(models): add six benchmark model families`

---

### P2.2 — Validation croisée imbriquée groupée

**Fichiers**
- Modifier `src/amr/data/loader.py` : groupes effectifs (`unknown` → `sra`).
- Créer `src/amr/benchmark/cv.py`, `src/amr/benchmark/__init__.py`.
- Créer `tests/test_cv.py`.

**Interfaces**
```python
@dataclass(frozen=True)
class BenchmarkResult:
    folds: pd.DataFrame   # family, seed, fold, method, metrics, threshold
    summary: pd.DataFrame # family, seed, n_folds, {metric}_mean, {metric}_std
    winner: str
    calibration_method: str

def run_benchmark(
    config: AppConfig,
    splits: Splits,
    *,
    families: Sequence[str] | None = None,
) -> BenchmarkResult: ...
```
- Pli externe : `StratifiedGroupKFold(n_splits=config.benchmark.n_splits,
  shuffle=True, random_state=config.benchmark.final_seed)` sur `splits.train`.
  Les folds ne dépendent pas des seeds.
- Split interne : `StratifiedGroupKFold(n_splits=max(2, round(1/fraction)),
  shuffle=True, random_state=config.benchmark.final_seed + fold)` ; premier
  fold = validation interne (~15 %). Le split interne est groupé, jamais le test.
- Dans chaque pli externe et pour chaque (famille, seed) :
  - ajuster sur la partie « fit » du split interne (MLP reçoit `eval_set` =
    split interne) ;
  - prédire le split interne, choisir le seuil F1 par méthode calibrée ;
  - ajuster chaque calibrateur de `config.calibration.methods` sur le split
    interne, calibrer le split externe, calculer `binary_metrics` ;
  - stocker une ligne par méthode dans `folds`.
- Après les plis : gagnant = famille avec la meilleure PR-AUC moyenne
  (`mean` sur plis × seeds) ; `calibration_method` = méthode au Brier moyen le
  plus bas sur les plis externes de la famille gagnante ; `summary` = moyenne
  et écart-type par (famille, seed) des métriques pour cette méthode.
- `n_folds` dans `summary` = nombre de plis externes.
- Familles déterministes : `seed = config.benchmark.final_seed` uniquement.

**Tests (TDD)**
1. `loader.py` : un metadata avec `mlst_group="unknown"` et `sra="S1"` donne
   `groups == "S1"`.
2. Aucune fuite de groupe : pour chaque pli externe, les groupes du test externe
   sont disjoints de ceux du train externe (helper public
   `outer_grouped_splits(y, groups, n_splits, seed)`).
3. `run_benchmark` sur un petit jeu synthétique (config `n_splits=3`,
   `seeds=[1, 2]`, 5 features, 180 lignes, `families=["lasso", "random_forest"]`,
   MLP désactivé) : 2 familles → lasso 3 lignes de plis par méthode, RF 6 ;
   `summary` a `n_folds=3`, colonnes `_mean`/`_std` ; gagnant ∈ familles ;
   seuils et métriques finis.
4. Les familles déterministes ne sont pas répétées par seed.
5. Aucun index de `splits.test` n'apparaît dans les métriques (aucun accès au
   test) — testé via un `Splits` dont le test lève une exception au moindre
   accès (`__getattr__` piège ou objet sentinelle).

**Commit** : `feat(benchmark): add nested grouped cross-validation runner`

---

### P2.3 — Candidat final et artefact déployable

**Fichiers**
- Créer `src/amr/benchmark/candidate.py`.
- Créer `tests/test_candidate.py`.

**Interfaces**
```python
@dataclass
class Candidate:
    family: str
    seed: int
    calibration_method: str
    model: Any
    calibrator: ProbabilityCalibrator
    threshold: float
    feature_schema: list[str]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    test_ci: dict[str, tuple[float, float]]
    subgroups: pd.DataFrame
    shap_global: pd.DataFrame
    config_hash: str
    dataset_sha256: str
    split_sha256: str
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...

def select_winner(result: BenchmarkResult) -> str: ...
def train_candidate(
    config: AppConfig,
    splits: Splits,
    *,
    family: str,
    calibration_method: str,
) -> Candidate: ...
def save_candidate(candidate: Candidate, path: str | Path) -> Path: ...
def load_candidate(path: str | Path) -> Candidate: ...
```
- `select_winner` : famille de PR-AUC moyenne maximale dans `result.summary`.
- `train_candidate` :
  - colonnes `feature_schema = list(splits.train.X.columns)` ;
  - gagnant ajusté sur le train seul (MLP : split interne groupé 15 % pour
    l'early stopping, comme en CV) ; jamais val/test dans le fit ;
  - probabilités validation → calibrateur ajusté sur validation (méthode
    fournie) → seuil F1 sur validation calibrée ;
  - `val_metrics = binary_metrics(y_val, calibré_val, threshold)` ;
  - `test_metrics` + IC bootstrap (PR-AUC, ROC-AUC, Brier, F1, rappel au
    seuil ; 1000 tirages, seed `final_seed`) ;
  - `subgroups = subgroup_metrics(y_test, calibré_test, groups_test, threshold,
    min_size=30)` ;
  - `shap_global = explain_global(model, X_val, seed=final_seed)` ; si
    `UnsupportedExplainerError` (MLP), DataFrame vide avec colonnes
    `feature`, `mean_abs_shap` ;
  - hashes : `config_hash` (SHA-256 de `config.model_dump_json()`),
    `dataset_sha256` (`sha256_file(config.paths.processed)` si présent, sinon
    `"missing"`), `split_sha256 = splits_hash(config.paths.splits_dir)`.
- `Candidate.predict_proba` : `model.predict_proba(X)[:, 1]` →
  `calibrator.transform` → validation des colonnes/ordre via `feature_schema`.
- `save_candidate` / `load_candidate` : joblib, round-trip exact.

**Tests (TDD)**
1. `select_winner` choisit la famille à meilleure PR-AUC moyenne.
2. `train_candidate` sur splits synthétiques : `feature_schema` = colonnes
   train dans l'ordre ; `threshold` ∈ [0, 1] ; métriques val/test présentes ;
   IC ordonnés (`lo <= hi`) ; sous-groupes avec `n >= 30` ; SHAP non vide pour
   lasso.
3. Fit sans fuite : monkeypatch de `make_model` enregistre les lignes vues par
   `fit` ; aucune ligne de val/test (indices/colonnes distincts).
4. `save_candidate` puis `load_candidate` → `predict_proba` identiques
   (`np.allclose`).
5. MLP candidat : SHAP vide sans crash.
6. `predict_proba` avec colonnes désordonnées → `ValueError`.

**Commit** : `feat(benchmark): add final candidate training and artifact`

---

### P2.4 — MLflow tracking, registre, lineage

**Fichiers**
- Créer `src/amr/registry/mlflow_utils.py`, `src/amr/registry/tracking.py`,
  `src/amr/registry/__init__.py`.
- Créer `tests/test_tracking.py`.

**Interfaces**
```python
def git_sha() -> str: ...
def config_hash(config: AppConfig) -> str: ...
def log_benchmark(
    config: AppConfig,
    result: BenchmarkResult,
    *,
    config_path: str | Path,
) -> str: ...  # run_id parent

def log_candidate(
    config: AppConfig,
    candidate: Candidate,
    *,
    benchmark_run_id: str,
) -> tuple[str, int]: ...  # (run_id candidat, version enregistrée)
```
- Tags de lineage communs : `git_sha`, `config_hash`, `dataset_sha256`,
  `split_sha256`.
- Run parent benchmark : tags `role=benchmark`, `winner` ; params
  (`n_splits`, `seeds`, `inner_val_fraction`) ; métriques CV moyennes du
  gagnant (`pr_auc_mean`, `brier_mean`, `recall_mean`, etc.) ; artefact YAML de
  config ; un run enfant par (famille, seed) : params `family`, `seed`,
  métriques par pli `fold_{i}_{metric}` + `{metric}_mean`/`{metric}_std`,
  tag `role=child`.
- Run candidat : run séparé, tags `role=candidate`, `benchmark_run_id`,
  `family`, `calibration_method`, `seed`, lineage ; métriques `val_*` et
  `test_*` ; artefacts : `model.joblib`, `feature_schema.json`,
  `subgroups.csv`, `shap_global.csv` (si non vide), `test_ci.json`.
- Enregistrement : `mlflow.pyfunc.log_model(name="model", python_model=
  CandidatePyfunc(), artifacts={"candidate": <joblib>}, registered_model_name=
  config.registry.model_name, signature=...)` → une version. Puis alias
  `staging` sur cette version via `MlflowClient.set_registered_model_alias`.
  Aucun alias `production`.
- `CandidatePyfunc.predict` : recharge le joblib et renvoie la probabilité
  calibrée (1D).
- Tests avec URI temporaire `sqlite:///{tmp}/mlflow.db` (`MLFLOW_TRACKING_URI`
  et `mlflow.set_registry_uri`) ; aucun réseau.

**Tests (TDD)**
1. `log_benchmark` crée 1 run parent + N runs enfants dans l'expérience
   configurée ; tags de lineage présents ; métriques et params attendus.
2. `log_candidate` crée un run `role=candidate` avec lien benchmark, métriques
   val/test, artefacts ; une version du modèle enregistré ; alias `staging`
   pointe dessus ; pas d'alias `production`.
3. Deux candidats → deux versions, `staging` déplacé sur la dernière.

**Commit** : `feat(registry): log benchmark runs and register candidates in MLflow`

---

### P2.5 — CLI de base + tests lents

**Fichiers**
- Créer `src/amr/cli.py`.
- Créer `tests/test_cli.py`, `tests/slow/test_regression.py`.
- Vérifier `pyproject.toml` (`amr = "amr.cli:main"` déjà déclaré).

**Interfaces CLI**
```text
amr validate-data [--config configs/ciprofloxacin.yaml] [--input fichier.csv|parquet]
amr benchmark     [--config configs/ciprofloxacin.yaml] [--tracking-uri URI]
amr gwas-report   [--config configs/ciprofloxacin.yaml]
```
- `validate-data` :
  - sans `--input` : charge les splits, affiche compteurs et prévalences par
    split, hashes dataset/split, écrit `reports/validation.md` ;
  - avec `--input` : lit CSV/Parquet, `validate_features`, écrit le rapport
    (lignes, colonnes, features, aucune valeur manquante) dans
    `reports/validation.md`.
- `benchmark` : config + splits → `run_benchmark` → `select_winner` +
  `calibration_method` → `train_candidate` → `log_benchmark` + `log_candidate`
  → sauvegarde `reports/candidate.joblib` et `reports/benchmark_summary.csv`.
  Affiche gagnant, version, run_id.
- `gwas-report` : `load_splits` → `run_gwas(splits.train.X, splits.train.y)` →
  `write_gwas_report(results, reports_dir)`.
- Tests CLI : `--help` ; `validate-data --input` sur un CSV synthétique ;
  `gwas-report` sur splits synthétiques dans un dossier temporaire (monkeypatch
  config paths ou écrire dans tmp).

**Tests lents (`pytest -m slow`)**
- Intégrité des splits réels : compteurs train/val/test, prévalences conformes
  au README (§ données), aucun groupe partagé entre splits.
- XGBoost « chemin notebook » : défauts `XGBClassifier(random_state=42)`,
  seuil F1 sur validation, PR-AUC test ∈ [0.941, 0.961] (README : 0,951).
- Les tests rapides (`pytest -m "not slow"`) restent verts et n'importent pas
  les données réelles.

**Commit** : `feat(cli): add validate-data, benchmark and gwas-report commands`

---

## Vérification finale

```bash
uv run pytest -m "not slow"
uv run pytest -m slow
uv run ruff check src tests
uv run mypy src
```

Mettre à jour le ledger `.superpowers/sdd/` et signaler tout écart.
