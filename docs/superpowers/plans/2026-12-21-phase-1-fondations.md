# AMR Intelligence Platform — Phase 1 (Fondations) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Poser les fondations testées de la plateforme : package uv, config Pydantic centralisée, données cipro chargées/validées/hashées, métriques, calibration, bootstrap, SHAP sur validation et GWAS sur le train.

**Architecture:** Créer `src/amr/` (layout src, Python 3.11) avec des modules focalisés : `config.py`, `data/`, `evaluation/`, `explain/`, `gwas/`. Les scripts existants de splits sont déplacés dans `src/amr/data/` et leurs fichiers `metadata_*.parquet` sont commités. Les notebooks ne bougent pas.

**Tech Stack:** Python 3.11, uv, pydantic v2, PyYAML, pandas, pyarrow, pandera, scikit-learn, xgboost, shap, scipy, matplotlib, joblib, pytest, hypothesis, ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-12-21-amr-intelligence-platform-design.md` (sections 6.1, 6.2, 6.4, 6.5, 6.11, 6.13). Backlog maître : `docs/superpowers/plans/2026-12-21-amr-intelligence-platform-backlog.md`.

## Global Constraints

- Python 3.11, `uv`, `pyproject.toml` à la racine, layout `src/amr/`.
- Ne pas modifier les notebooks ni les données existantes. Seul ajout autorisé dans `data/` : `data/splits_snp_3way/metadata_{train,val,test}.parquet` (+ `split_summary.json` régénéré).
- Le test (`X_test`, `y_test`) ne sert jamais à choisir ; SHAP uniquement sur la validation.
- Code et messages de commit en anglais ; commentaires courts en français comme dans le dépôt.
- Toute dépendance ajoutée est déclarée dans `pyproject.toml`. `ruff` et `mypy` passent sur le code touché.
- Tests réels (lecture des parquet) autorisés dans cette phase ; les entraînements lourds seront `@pytest.mark.slow` (Phase 2).

## Review Focus

- Groupe MLST `unknown` → un groupe unique par `sra` ; aucun groupe MLST dans deux splits — testé P1.2.
- Splits sans `metadata_*.parquet` (clone frais) → erreur explicite avec la commande de régénération — testé P1.3.
- Une seule classe dans `y` → erreur claire de métriques, bootstrap et GWAS, jamais de NaN — testé P1.4, P1.6, P1.8.
- Scores surconfiants → la calibration réduit le Brier et reste dans [0,1] — testé P1.5.
- Modèle sans explicateur supporté (MLP) → `UnsupportedExplainerError`, jamais une explication fausse — testé P1.7.

---

### Task P1.1: Packaging, config Pydantic, YAML cipro

**Files:**
- Create: `pyproject.toml`
- Create: `src/amr/__init__.py`
- Create: `src/amr/config.py`
- Create: `configs/ciprofloxacin.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: rien.
- Produces: `AppConfig` (Pydantic v2, `extra="forbid"`) avec `dataset`, `paths` (`PathsConfig`: `processed`, `splits_dir`, `predictions_log`, `reports_dir`), `target`, `groups_column`, `n_features`, `benchmark` (`BenchmarkConfig`: `n_splits`, `inner_val_fraction`, `seeds`, `final_seed`), `models` (`ModelsConfig` avec champs `lasso`, `pca_lr`, `pls_lr`, `random_forest`, `xgboost`, `mlp` : `dict[str, Any]`), `gate` (`GateConfig`), `calibration` (`CalibrationConfig`: `methods`), `registry` (`RegistryConfig`: `model_name`, `experiment_name`), `serving` (`ServingConfig`: `antibiotic`, `explain_top_k`), `drift` (`DriftConfig`: `psi_threshold`, `top_n_features`) ; `load_config(path: str | Path = "configs/ciprofloxacin.yaml") -> AppConfig`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from pathlib import Path

import pytest
from pydantic import ValidationError

from amr.config import AppConfig, load_config

CONFIG = Path("configs/ciprofloxacin.yaml")


def test_load_ciprofloxacin_config():
    cfg = load_config(CONFIG)
    assert cfg.dataset == "ciprofloxacin"
    assert cfg.n_features == 20929
    assert cfg.benchmark.n_splits == 5
    assert cfg.benchmark.inner_val_fraction == pytest.approx(0.15)
    assert cfg.benchmark.seeds == [42, 43, 44]
    assert cfg.benchmark.final_seed == 42
    assert cfg.models.lasso["C"] == 0.05
    assert cfg.models.pca_lr["n_components"] == 50
    assert cfg.models.pls_lr["n_components"] == 10
    assert cfg.gate.min_pr_auc_cv == 0.90
    assert cfg.gate.max_brier_calibrated_cv == 0.10
    assert cfg.gate.min_recall_cv == 0.85
    assert cfg.registry.model_name == "ciprofloxacin-resistance"
    assert cfg.registry.experiment_name == "amr-ciprofloxacin"


def test_config_rejects_unknown_key():
    data = load_config(CONFIG).model_dump()
    data["unexpected"] = 1
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)


def test_config_rejects_bad_split_count():
    data = load_config(CONFIG).model_dump()
    data["benchmark"]["n_splits"] = 1
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)


def test_config_rejects_bad_inner_fraction():
    data = load_config(CONFIG).model_dump()
    data["benchmark"]["inner_val_fraction"] = 1.2
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'amr'` — après `uv sync`, ou échec de `uv sync` tant que `pyproject.toml` manque).

- [ ] **Step 3: Create `pyproject.toml`, `src/amr/__init__.py`, `src/amr/config.py`, `configs/ciprofloxacin.yaml`**

`pyproject.toml`:

```toml
[project]
name = "amr-intelligence"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "numpy", "pandas", "pyarrow", "pyyaml", "pydantic>=2", "pandera",
    "scikit-learn", "xgboost", "torch", "shap", "mlflow>=3", "scipy",
    "matplotlib", "joblib", "fastapi", "uvicorn", "streamlit", "typer",
]

[dependency-groups]
dev = ["pytest", "hypothesis", "httpx", "ruff", "mypy"]

[project.scripts]
amr = "amr.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/amr"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["slow: tests lents sur les donnees reelles"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]

[tool.mypy]
python_version = "3.11"
files = ["src"]
ignore_missing_imports = true
warn_unused_ignores = true
```

`src/amr/__init__.py` : `__version__ = "0.1.0"`.

`src/amr/config.py` : classes Pydantic v2 listées dans **Interfaces**, avec
`Field(ge=2)` sur `n_splits`, `Field(gt=0, lt=1)` sur `inner_val_fraction`,
`Field(min_length=1)` sur `seeds` ; `PathsConfig` avec des champs `Path` ;
`CalibrationConfig.methods: list[Literal["sigmoid", "isotonic"]]` ;
`load_config` lit le YAML avec `yaml.safe_load` puis `AppConfig.model_validate`.

`configs/ciprofloxacin.yaml` :

```yaml
dataset: ciprofloxacin
paths:
  processed: data/processed/ecoli_ciprofloxacin_snp.parquet
  splits_dir: data/splits_snp_3way
  predictions_log: logs/predictions.jsonl
  reports_dir: reports
target: y
groups_column: mlst_group
n_features: 20929
benchmark:
  n_splits: 5
  inner_val_fraction: 0.15
  seeds: [42, 43, 44]
  final_seed: 42
models:
  lasso: {C: 0.05, max_iter: 5000}
  pca_lr: {n_components: 50, C: 1.0, max_iter: 5000}
  pls_lr: {n_components: 10, C: 1.0, max_iter: 5000}
  random_forest: {}
  xgboost: {}
  mlp:
    hidden_dims: [512, 128, 32]
    dropout: [0.3, 0.2, 0.0]
    lr: 0.001
    weight_decay: 0.0001
    batch_size: 64
    max_epochs: 200
    patience: 15
gate:
  min_pr_auc_cv: 0.90
  max_brier_calibrated_cv: 0.10
  min_recall_cv: 0.85
calibration:
  methods: [sigmoid, isotonic]
registry:
  model_name: ciprofloxacin-resistance
  experiment_name: amr-ciprofloxacin
serving:
  antibiotic: ciprofloxacin
  explain_top_k: 10
drift:
  psi_threshold: 0.2
  top_n_features: 50
```

- [ ] **Step 4: Install and run the tests**

Run: `uv sync && uv run pytest tests/test_config.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock src/amr/__init__.py src/amr/config.py configs/ciprofloxacin.yaml tests/test_config.py
git commit -m "chore: bootstrap uv package and central ciprofloxacin config"
```

---

### Task P1.2: Scripts de splits dans le package + métadonnées

**Files:**
- Move: `src/make_3way_splits_snp.py` → `src/amr/data/make_splits.py`
- Move: `src/make_3way_splits_all_snp.py` → `src/amr/data/make_3way_splits_all_snp.py`
- Move: `src/add_qrdr_snps.py` → `src/amr/data/add_qrdr_snps.py`
- Create: `src/amr/data/__init__.py`
- Create (générés) : `data/splits_snp_3way/metadata_train.parquet`, `metadata_val.parquet`, `metadata_test.parquet`, `split_summary.json`
- Test: `tests/test_splits.py`

**Interfaces:**
- Consumes: rien (script autonome).
- Produces: `group_labels(meta: pd.DataFrame) -> np.ndarray` dans `amr.data.make_splits` (MLST ; `unknown` → `sra`) ; module exécutable via `uv run python -m amr.data.make_splits` (mêmes arguments qu'aujourd'hui, `--out` par défaut `data/splits_snp_3way`) ; `metadata_{split}.parquet` contient `sra`, `Genome.Name`, `mlst_group`, `y`, `split`, `fold_3way`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_splits.py
import pandas as pd

from amr.data.make_splits import group_labels


def test_group_labels_uses_sra_for_unknown():
    meta = pd.DataFrame(
        {"mlst_group": ["ST131", "unknown", "unknown"], "sra": ["a", "b", "c"]}
    )
    assert list(group_labels(meta)) == ["ST131", "b", "c"]


def test_committed_splits_have_no_group_overlap():
    metas = {
        split: pd.read_parquet(f"data/splits_snp_3way/metadata_{split}.parquet")
        for split in ("train", "val", "test")
    }
    assert [len(m) for m in metas.values()] == [4074, 932, 929]
    assert [int(m["y"].sum()) for m in metas.values()] == [975, 156, 154]
    groups = {
        split: set(m["mlst_group"].astype(str)) - {"unknown"}
        for split, m in metas.items()
    }
    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_splits.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'amr.data'` puis fichiers metadata absents).

- [ ] **Step 3: Move scripts and regenerate metadata**

```bash
mkdir -p src/amr/data
git mv src/make_3way_splits_snp.py src/amr/data/make_splits.py
git mv src/make_3way_splits_all_snp.py src/amr/data/make_3way_splits_all_snp.py
git mv src/add_qrdr_snps.py src/amr/data/add_qrdr_snps.py
touch src/amr/data/__init__.py
```

Dans `src/amr/data/make_splits.py` : aucune logique ne change, sauf renommer
`_group_labels` en `group_labels` (public) et mettre à jour son appel dans
`main()` ; le script reste exécutable en module (`if __name__ == "__main__":
main()`). Ne PAS écraser les splits commités sans vérifier qu'ils sont
identiques :

```bash
uv run python -m amr.data.make_splits --out /private/tmp/splits_check
uv run python - <<'EOF'
import pandas as pd
from pandas.testing import assert_frame_equal

for split in ("train", "val", "test"):
    for prefix in ("X", "y"):
        a = pd.read_parquet(f"data/splits_snp_3way/{prefix}_{split}.parquet")
        b = pd.read_parquet(f"/private/tmp/splits_check/{prefix}_{split}.parquet")
        assert_frame_equal(a, b)
print("SPLITS IDENTIQUES")
EOF
uv run python -m amr.data.make_splits
```

Si la comparaison échoue : **s'arrêter** et signaler (ne pas écraser les splits
versionnés). Sinon, `data/splits_snp_3way/` contient maintenant
`metadata_{train,val,test}.parquet` et `split_summary.json`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_splits.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/amr/data data/splits_snp_3way tests/test_splits.py
git commit -m "refactor(data): move split scripts into package and commit split metadata"
```

---

### Task P1.3: Chargement, validation Pandera, hashes

**Files:**
- Create: `src/amr/data/schemas.py`
- Create: `src/amr/data/loader.py`
- Create: `src/amr/data/hashing.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `AppConfig` (P1.1), fichiers `X_{split}.parquet`, `y_{split}.parquet`, `metadata_{split}.parquet` (P1.2).
- Produces:
  - `validate_features(X: pd.DataFrame) -> pd.DataFrame`, `validate_labels(y: pd.Series) -> pd.Series`, `validate_metadata(meta: pd.DataFrame) -> pd.DataFrame` (lèvent `ValueError` avec message clair) ;
  - `SplitData(X: pd.DataFrame, y: pd.Series, groups: pd.Series)` (dataclass frozen), `Splits(train, val, test)` (dataclass frozen) ;
  - `load_splits(config: AppConfig) -> Splits` ;
  - `sha256_file(path: Path) -> str`, `splits_hash(splits_dir: Path) -> str` (SHA-256 sur les lignes triées `f"{name}:{sha256_file(path)}\n"` des fichiers `X_*.parquet`, `y_*.parquet`, `metadata_*.parquet`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data.py
import shutil
from pathlib import Path

import pandas as pd
import pytest

from amr.config import load_config
from amr.data.hashing import sha256_file, splits_hash
from amr.data.loader import load_splits
from amr.data.schemas import validate_features, validate_labels

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")


def test_load_splits_real_counts():
    splits = load_splits(load_config(CONFIG_PATH))
    assert (len(splits.train.X), len(splits.val.X), len(splits.test.X)) == (4074, 932, 929)
    assert splits.train.X.shape[1] == 20929
    assert (int(splits.train.y.sum()), int(splits.val.y.sum()), int(splits.test.y.sum())) == (
        975,
        156,
        154,
    )
    assert len(splits.train.groups) == 4074
    assert set(splits.train.y.unique()) <= {0, 1}


def test_load_splits_requires_metadata(tmp_path):
    src = Path("data/splits_snp_3way")
    for split in ("train", "val", "test"):
        for prefix in ("X", "y"):
            shutil.copy(src / f"{prefix}_{split}.parquet", tmp_path / f"{prefix}_{split}.parquet")
    cfg = load_config(CONFIG_PATH).model_copy(
        update={"paths": load_config(CONFIG_PATH).paths.model_copy(update={"splits_dir": tmp_path})}
    )
    with pytest.raises(FileNotFoundError, match="make_splits"):
        load_splits(cfg)


def test_validate_features_rejects_non_binary():
    with pytest.raises(ValueError):
        validate_features(pd.DataFrame({"a": [0, 2]}))


def test_validate_features_rejects_nan():
    with pytest.raises(ValueError):
        validate_features(pd.DataFrame({"a": [0.0, float("nan")]}))


def test_validate_labels_rejects_non_binary():
    with pytest.raises(ValueError):
        validate_labels(pd.Series([0, 1, 2]))


def test_sha256_file_is_stable_and_detects_changes(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hello")
    digest = sha256_file(f)
    assert len(digest) == 64
    f.write_text("hello!")
    assert sha256_file(f) != digest


def test_splits_hash_detects_change(tmp_path):
    for name in ("X_train.parquet", "y_train.parquet", "metadata_train.parquet"):
        (tmp_path / name).write_bytes(b"same")
    h1 = splits_hash(tmp_path)
    (tmp_path / "X_train.parquet").write_bytes(b"changed")
    assert splits_hash(tmp_path) != h1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'amr.data.schemas'`).

- [ ] **Step 3: Implement the three modules**

`schemas.py` : validations explicites (valeurs binaires, absence de NaN, colonnes
non vides) ; les schémas Pandera `pa.DataFrameSchema` peuvent être utilisés à
l'intérieur mais les fonctions lèvent `ValueError` (ou laissent remonter une
erreur héritée de `ValueError`) avec un message lisible. `validate_metadata`
vérifie la présence de `mlst_group`, `split`, `y` et une longueur > 0.

`loader.py` : pour chaque split, chemins `X_{split}.parquet` (suffixe `val` pour
validation), `y_{split}.parquet`, `metadata_{split}.parquet` ; si un fichier
manque, `FileNotFoundError` dont le message contient
`uv run python -m amr.data.make_splits` ; `y` = colonne `target` de `y_{split}`
(ou colonne `y`) réindexée 0..n-1 ; `groups` = `metadata[groups_column]`
réindexé ; contrôle `len(X) == len(y) == len(metadata)` ; appelle les
validateurs ; retourne `Splits`.

`hashing.py` : `sha256_file` lit par blocs de 1 Mo ; `splits_hash` hash les
noms+digests triés des fichiers parquet `X_`, `y_`, `metadata_` du dossier.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_data.py -v`
Expected: PASS (7 tests).

- [ ] **Step 5: Commit**

```bash
git add src/amr/data tests/test_data.py
git commit -m "feat(data): load, validate and hash ciprofloxacin splits"
```

---

### Task P1.4: Métriques binaires et seuil F1

**Files:**
- Create: `src/amr/evaluation/__init__.py`
- Create: `src/amr/evaluation/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: rien.
- Produces: `binary_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]` avec les clés `accuracy`, `balanced_accuracy`, `precision`, `recall`, `specificity`, `f1`, `roc_auc`, `pr_auc`, `brier`, `threshold` ; `best_threshold(y_true, proba) -> float` (seuil qui maximise le F1, même algorithme que le notebook/`pipeline.py` : `precision_recall_curve`, argmax sur `scores[:-1]`). Une seule classe dans `y_true` → `ValueError`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_metrics.py
import numpy as np
import pytest
from sklearn.metrics import f1_score

from amr.evaluation.metrics import best_threshold, binary_metrics


def test_binary_metrics_known_confusion_matrix():
    y = [1, 1, 0, 0, 0]
    proba = [0.9, 0.4, 0.7, 0.2, 0.1]  # seuil 0.5 -> pred [1, 0, 1, 0, 0]
    m = binary_metrics(y, proba, threshold=0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["f1"] == pytest.approx(0.5)
    assert m["brier"] == pytest.approx(np.mean((np.array(proba) - np.array(y)) ** 2))
    assert set(m) == {
        "accuracy", "balanced_accuracy", "precision", "recall", "specificity",
        "f1", "roc_auc", "pr_auc", "brier", "threshold",
    }


def test_binary_metrics_perfect():
    y = [0, 1, 1, 0]
    proba = [0.01, 0.99, 0.98, 0.02]
    m = binary_metrics(y, proba)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["recall"] == 1.0
    assert m["specificity"] == 1.0


def test_binary_metrics_single_class_raises():
    with pytest.raises(ValueError):
        binary_metrics([1, 1], [0.2, 0.8])


def test_best_threshold_maximizes_f1():
    y = [0, 0, 1, 1]
    proba = [0.1, 0.2, 0.8, 0.9]
    thr = best_threshold(y, proba)
    assert f1_score(y, np.array(proba) >= thr) == pytest.approx(1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `metrics.py`**

Spécificité = `recall_score(y_true, pred, pos_label=0, zero_division=0)` ;
Brier = `brier_score_loss` ; PR-AUC = `average_precision_score` ;
ROC-AUC = `roc_auc_score` ; `best_threshold` reprend `_best_threshold` de
`src/pipeline.py` (supprimer la partie `min_precision` non utilisée).

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/amr/evaluation tests/test_metrics.py
git commit -m "feat(eval): add binary metrics and F1 threshold selection"
```

---

### Task P1.5: Calibration Platt / isotonic

**Files:**
- Create: `src/amr/evaluation/calibration.py`
- Test: `tests/test_calibration.py`

**Interfaces:**
- Consumes: rien.
- Produces:
  - `ProbabilityCalibrator(method: Literal["sigmoid", "isotonic"])` avec `fit(proba: np.ndarray, y_true) -> ProbabilityCalibrator` et `transform(proba: np.ndarray) -> np.ndarray` (sorties dans [0, 1]) ;
  - `select_calibrator(y_true, proba, methods: Sequence[str] = ("sigmoid", "isotonic")) -> tuple[ProbabilityCalibrator, dict[str, float]]` (Brier de chaque méthode ajustée, retourne celle au Brier minimal et le dict des Brier) ;
  - `reliability_curve_data(y_true, proba, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]`.
  Une seule classe → `ValueError`. Sérialisable avec `joblib.dump/load`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_calibration.py
import joblib
import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

from amr.evaluation.calibration import (
    ProbabilityCalibrator,
    reliability_curve_data,
    select_calibrator,
)


def _overconfident_sample(seed=0, n=5000):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < p).astype(int)
    logit = np.log(p / (1 - p))
    raw = 1 / (1 + np.exp(-3.0 * logit))  # surconfiant
    return y, raw


def test_sigmoid_calibrator_reduces_brier_on_overconfident_scores():
    y, raw = _overconfident_sample()
    cal = ProbabilityCalibrator("sigmoid").fit(raw, y)
    assert brier_score_loss(y, cal.transform(raw)) < brier_score_loss(y, raw)


def test_calibrator_outputs_in_unit_interval():
    y, raw = _overconfident_sample()
    for method in ("sigmoid", "isotonic"):
        out = ProbabilityCalibrator(method).fit(raw, y).transform(raw)
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_select_calibrator_returns_lowest_brier():
    y, raw = _overconfident_sample()
    cal, briers = select_calibrator(y, raw)
    assert briers[cal.method] == min(briers.values())


def test_calibrator_joblib_roundtrip(tmp_path):
    y, raw = _overconfident_sample()
    cal = select_calibrator(y, raw)[0]
    path = tmp_path / "cal.joblib"
    joblib.dump(cal, path)
    loaded = joblib.load(path)
    assert np.allclose(cal.transform(raw[:50]), loaded.transform(raw[:50]))


def test_calibrator_single_class_raises():
    with pytest.raises(ValueError):
        ProbabilityCalibrator("sigmoid").fit(np.array([0.1, 0.9]), [1, 1])


def test_reliability_curve_data_lengths():
    y, raw = _overconfident_sample(n=500)
    pred, true = reliability_curve_data(y, raw, n_bins=5)
    assert len(pred) == len(true) <= 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_calibration.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `calibration.py`**

`sigmoid` : `LogisticRegression` à une variable sur `logit(clip(proba, 1e-6, 1-1e-6))` ;
`isotonic` : `IsotonicRegression(out_of_bounds="clip")` sur `proba`. Les deux
étapes sklearn sont stockées comme attributs (pickle/joblib compatible).
`reliability_curve_data` enveloppe `sklearn.calibration.calibration_curve`
(`strategy="quantile"`).

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_calibration.py -v`
Expected: PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add src/amr/evaluation/calibration.py tests/test_calibration.py
git commit -m "feat(eval): add Platt and isotonic calibration selection"
```

---

### Task P1.6: Bootstrap et sous-groupes

**Files:**
- Create: `src/amr/evaluation/bootstrap.py`
- Create: `src/amr/evaluation/subgroups.py`
- Test: `tests/test_bootstrap.py`, `tests/test_subgroups.py`

**Interfaces:**
- Consumes: `binary_metrics` (P1.4).
- Produces:
  - `bootstrap_ci(y_true, proba, metric_fn: Callable[[np.ndarray, np.ndarray], float], n_resamples: int = 1000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]` ; les tirages avec une seule classe sont ignorés ; s'il n'en reste aucun → `ValueError` ;
  - `subgroup_metrics(y_true, proba, groups, threshold: float, min_size: int = 30) -> pd.DataFrame` avec colonnes `group`, `n`, `n_positive` + clés de `binary_metrics` ; groupes de taille `< min_size` ou à classe unique exclus ; trié par `group`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bootstrap.py
import numpy as np

from amr.evaluation.bootstrap import bootstrap_ci
from amr.evaluation.metrics import binary_metrics


def _sample():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    y[:10] = 1
    proba = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.1, 400), 0, 1)
    return y, proba


def test_bootstrap_ci_is_reproducible_and_ordered():
    y, proba = _sample()
    fn = lambda yt, p: binary_metrics(yt, p, 0.5)["recall"]  # noqa: E731
    ci1 = bootstrap_ci(y, proba, fn, n_resamples=200, seed=42)
    ci2 = bootstrap_ci(y, proba, fn, n_resamples=200, seed=42)
    assert ci1 == ci2
    assert 0.0 <= ci1[0] <= ci1[1] <= 1.0


def test_bootstrap_no_nan_with_small_sample():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.1, 0.9, 0.2, 0.8])
    fn = lambda yt, p: binary_metrics(yt, p, 0.5)["f1"]  # noqa: E731
    lo, hi = bootstrap_ci(y, proba, fn, n_resamples=100, seed=1)
    assert np.isfinite(lo) and np.isfinite(hi)
```

```python
# tests/test_subgroups.py
import numpy as np
import pandas as pd

from amr.evaluation.subgroups import subgroup_metrics


def test_subgroup_metrics_excludes_small_and_single_class_groups():
    rng = np.random.default_rng(0)
    groups = pd.Series(["A"] * 40 + ["B"] * 5 + ["C"] * 40)
    y = pd.Series([0, 1] * 20 + [0, 1, 0, 1, 0] + [1] * 40)
    proba = np.where(y == 1, 0.8, 0.2) + rng.normal(0, 0.05, len(y))
    df = subgroup_metrics(y, proba, groups, threshold=0.5, min_size=30)
    assert list(df["group"]) == ["A"]  # B trop petit, C a une seule classe
    assert int(df.loc[0, "n"]) == 40
    assert "pr_auc" in df.columns and "recall" in df.columns
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_bootstrap.py tests/test_subgroups.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `bootstrap.py` and `subgroups.py`**

`bootstrap.py` : tirages `rng = np.random.default_rng(seed)`, indices
`rng.integers(0, n, n)`, garder les tirages avec `len(np.unique(y_boot)) == 2`,
retour `tuple(np.percentile(values, [100*alpha/2, 100*(1-alpha/2)]))`.

`subgroups.py` : pour chaque groupe trié, si `len < min_size` ou
`y.nunique() < 2` → ignorer ; sinon une ligne avec `binary_metrics` ; si aucune
ligne → DataFrame vide avec les colonnes attendues.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_bootstrap.py tests/test_subgroups.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/amr/evaluation/bootstrap.py src/amr/evaluation/subgroups.py tests/test_bootstrap.py tests/test_subgroups.py
git commit -m "feat(eval): add bootstrap confidence intervals and subgroup metrics"
```

---

### Task P1.7: SHAP global et local

**Files:**
- Create: `src/amr/explain/__init__.py`
- Create: `src/amr/explain/shap_explainer.py`
- Test: `tests/test_explain.py`

**Interfaces:**
- Consumes: aucun module précédent.
- Produces:
  - `UnsupportedExplainerError(Exception)` ;
  - `linear_shap_values(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]` (valeurs SHAP en espace marge + valeur de base, pour pipeline linéaire `StandardScaler` → (`PCA` ou `PLSRegression` éventuels) → `LogisticRegression`) ;
  - `explain_global(model, X_val: pd.DataFrame, max_samples: int = 1000, seed: int = 42) -> pd.DataFrame` colonnes `feature`, `mean_abs_shap` triées décroissant ;
  - `explain_local(model, x_row: pd.DataFrame, background: pd.DataFrame, top_k: int = 10) -> pd.DataFrame` colonnes `feature`, `value`, `shap` triées par `|shap|` décroissant, limité à `top_k`.
  Arbres (`XGBClassifier`, `RandomForestClassifier`) → `shap.TreeExplainer` ; pipelines linéaires → coefficients équivalents en espace original ; tout autre modèle (dont MLP) → `UnsupportedExplainerError`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_explain.py
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from amr.explain.shap_explainer import (
    UnsupportedExplainerError,
    explain_global,
    explain_local,
    linear_shap_values,
)


@pytest.fixture()
def tiny_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 2, size=(300, 6)), columns=[f"f{i}" for i in range(6)])
    y = pd.Series((X["f0"] * 0.8 + X["f1"] * 0.4 + rng.normal(0, 0.1, 300)) > 0.6).astype(int)
    return X.iloc[:200], y.iloc[:200], X.iloc[200:], y.iloc[200:]


def test_explain_global_sorted_and_limited(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    model = XGBClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X_train, y_train)
    df = explain_global(model, X_val, max_samples=50)
    assert list(df.columns) == ["feature", "mean_abs_shap"]
    assert len(df) == 6
    assert df["mean_abs_shap"].is_monotonic_decreasing


def test_explain_local_top_k(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    model = XGBClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X_train, y_train)
    out = explain_local(model, X_val.iloc[[0]], background=X_val.iloc[:50], top_k=3)
    assert list(out.columns) == ["feature", "value", "shap"]
    assert len(out) == 3
    assert out["shap"].abs().is_monotonic_decreasing


def test_linear_pipeline_additivity(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=1000),
    ).fit(np.asarray(X_train, dtype=float), y_train)
    X_eval = X_val.iloc[:20].astype(float)
    values, base = linear_shap_values(pipe, X_eval)
    margin = pipe.decision_function(np.asarray(X_eval, dtype=float))
    assert np.allclose(values.sum(axis=1) + base, margin, atol=1e-6)


def test_unsupported_model_raises(tiny_data):
    _, _, X_val, _ = tiny_data
    with pytest.raises(UnsupportedExplainerError):
        explain_global(object(), X_val)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_explain.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `shap_explainer.py`**

- Détection : `XGBClassifier` / `RandomForestClassifier` → `TreeExplainer`
  (`shap_values.values` pour un modèle binaire ; pour RF prendre la classe 1 si
  nécessaire).
- Pipeline linéaire : composer les coefficients jusqu'à l'espace original
  (`StandardScaler`: `coef / scale_`, `intercept - coef·mean/scale` ; `PCA` :
  `coef @ components_`, retrancher `pca.mean_` ; `PLSRegression` :
  `(coef @ x_rotations_.T)` puis dé-normalisation `_x_mean` / `_x_std`), puis
  `shap = coef_eff * (x - background_mean)` et
  `base = intercept_eff + coef_eff · background_mean`. `linear_shap_values`
  utilise la moyenne de `X` comme référence.
- `explain_global` : `random_state` échantillonne `max_samples` lignes de
  `X_val` ; moyenne de `|shap|` ; tri décroissant.
- `explain_local` : lignes de `background` comme référence ; tri par `|shap|`
  décroissant, `head(top_k)`.
- Tout autre modèle → `UnsupportedExplainerError("Model family has no supported
  SHAP explainer")`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_explain.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/amr/explain tests/test_explain.py
git commit -m "feat(explain): add global and local SHAP explanations"
```

---

### Task P1.8: GWAS sur le train

**Files:**
- Create: `src/amr/gwas/__init__.py`
- Create: `src/amr/gwas/association.py`
- Create: `src/amr/gwas/report.py`
- Test: `tests/test_gwas.py`

**Interfaces:**
- Consumes: rien.
- Produces:
  - `run_gwas(X: pd.DataFrame, y: pd.Series, min_expected: float = 5.0) -> pd.DataFrame` colonnes `feature`, `odds_ratio`, `p_value`, `q_value`, `p_bonferroni` ; chi² si toutes les cellules attendues ≥ `min_expected`, sinon Fisher exact ; correction de Haldane-Anscombe (+0,5 à chaque cellule) si une cellule observée est nulle ; BH pour `q_value` ; `y` à une seule classe ou `len(X) != len(y)` → `ValueError` ;
  - `write_gwas_report(results: pd.DataFrame, out_dir: Path, top_n: int = 20) -> Path` écrit `gwas_results.csv`, `manhattan.png`, `top20.md` (contient la limite de confusion par lignage : « confounded by lineage » / « association is not causation »).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_gwas.py
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisher_exact

from amr.gwas.association import run_gwas
from amr.gwas.report import write_gwas_report


def _known_table():
    # f présent : 40 R / 10 S ; absent : 10 R / 40 S -> OR = 16
    X = pd.DataFrame({"f": [1] * 50 + [0] * 50, "g": [0, 1] * 50})
    y = pd.Series([1] * 40 + [0] * 10 + [1] * 10 + [0] * 40)
    return X, y


def test_run_gwas_known_table():
    X, y = _known_table()
    df = run_gwas(X, y)
    assert list(df.columns) == ["feature", "odds_ratio", "p_value", "q_value", "p_bonferroni"]
    row = df.set_index("feature").loc["f"]
    assert row["odds_ratio"] == pytest.approx(16.0)
    assert row["p_value"] < 1e-6


def test_q_values_are_bh_corrected():
    X, y = _known_table()
    df = run_gwas(X, y).sort_values("p_value").reset_index(drop=True)
    p = df["p_value"].to_numpy()
    m = len(p)
    expected = np.minimum.accumulate((p * m / np.arange(1, m + 1))[::-1])[::-1]
    expected = np.clip(expected, 0, 1)
    assert np.allclose(df["q_value"].to_numpy(), expected)
    assert np.allclose(df["p_bonferroni"].to_numpy(), np.clip(p * m, 0, 1))


def test_fisher_used_for_small_expected_counts():
    # rare=1 : 2 R / 98 S ; rare=0 : 0 R / 100 S -> cellule attendue = 1 < 5
    X = pd.DataFrame({"rare": [1] * 100 + [0] * 100})
    y = pd.Series([1, 1] + [0] * 98 + [0] * 100)
    df = run_gwas(X, y)
    assert df.loc[0, "p_value"] == pytest.approx(fisher_exact([[2, 98], [0, 100]])[1])


def test_gwas_single_class_raises():
    with pytest.raises(ValueError):
        run_gwas(pd.DataFrame({"f": [0, 1, 0, 1]}), pd.Series([1, 1, 1, 1]))


def test_write_gwas_report(tmp_path):
    X, y = _known_table()
    out = write_gwas_report(run_gwas(X, y), tmp_path)
    assert (out / "gwas_results.csv").exists()
    assert (out / "manhattan.png").exists()
    assert (out / "top20.md").exists()
    text = (out / "top20.md").read_text().lower()
    assert "lineage" in text and ("causal" in text or "confound" in text)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_gwas.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `association.py` and `report.py`**

- Pour chaque colonne : `a = ((x == 1) & (y == 1)).sum()`, `b = ((x == 1) & (y == 0)).sum()`,
  `c = ((x == 0) & (y == 1)).sum()`, `d = ((x == 0) & (y == 0)).sum()` ; tableau
  `[[a, b], [c, d]]`.
- Correction Haldane `+0.5` partout si `min(a, b, c, d) == 0` (odds ratio et tests
  calculés sur le tableau corrigé).
- `odds_ratio = (a * d) / (b * c)`.
- `chi2_contingency(table, correction=False)` si `min(expected) >= min_expected`,
  sinon `fisher_exact(table)`.
- BH : `p_trié * m / rang`, cumul min depuis la fin, clip [0, 1] ; Bonferroni :
  `min(p * m, 1)`.
- Rapport : `gwas_results.csv` (tri par `p_value`), Manhattan plot
  (`feature` index sur l'axe x, `-log10(p_value)` sur y, ligne seuil
  `-log10(0.05 / m)`), `top20.md` avec les `top_n` lignes + paragraphe de limite
  (« Associations are confounded by lineage (population structure); association
  is not causation. »).

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_gwas.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/amr/gwas tests/test_gwas.py
git commit -m "feat(gwas): add train-only association report"
```

---

## Fin de phase — vérification

- [ ] `uv run pytest -v` : tous les tests de la phase passent.
- [ ] `uv run ruff check src tests` et `uv run mypy src` : verts.
- [ ] `git log --oneline -9` montre les 8 commits de la phase.
- [ ] Passer à la Phase 2 du backlog (`docs/superpowers/plans/2026-12-21-amr-intelligence-platform-backlog.md`).
