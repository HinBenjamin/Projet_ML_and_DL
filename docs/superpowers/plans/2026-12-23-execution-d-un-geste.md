# Exécution d'un seul geste — Plan de réalisation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Une commande `amr run configs/<cible>.yaml` qui enchaîne la chaîne complète, reprend là où une erreur l'a arrêtée, et laisse un dossier d'exécution contenant la configuration figée, le journal, la fiche de suivi et les figures.

**Architecture:** Un paquet `amr.run` orchestre des fonctions qui existent déjà (`run_benchmark`, `evaluate_gate`, `baseline_gap`, `subgroup_metrics`, `dataset_sha256`). Les deux scripts de données n'exposent aucune fonction appelable — toute leur logique est dans `main()` — ils sont donc lancés en sous-processus `python -m`, leur sortie recopiée dans le journal. Rien de ce qui marche n'est réécrit. La reprise repose sur un fichier témoin par étape, contenant l'empreinte de ses entrées.

**Tech Stack:** Python 3.11, typer, pydantic, pandas, scikit-learn, pytest. Aucune dépendance nouvelle.

**Spec:** `docs/superpowers/specs/2026-12-23-execution-d-un-geste-design.md` (dans le dépôt de la plateforme, `Projet_ML_DL/`)

## Global Constraints

- Aucune dépendance nouvelle.
- `StrictModel` a `extra="forbid"` : tout nouveau champ de configuration doit être optionnel, sinon `configs/ciprofloxacin.yaml` et `configs/cefotaxime.yaml` cessent de se charger.
- `run` n'appelle jamais `promote_candidate`. La barrière est évaluée et rapportée ; la promotion reste `amr promote`.
- Le journal est en texte nu, sans couleur ni cadre.
- La fiche reprend les jetons de `site/index.html` : fond `#09090b`, panneaux `#111113`, bordures `#26262b`, texte `#e7e7ea`, texte secondaire `#a1a1aa`, titres Silkscreen, corps JetBrains Mono, aucun angle arrondi. Marques de données : `#16a34a`, et `#8b5cf6` pour une seconde série.
- Aucune affirmation scientifique produite par le code. La fiche rapporte des chiffres mesurés et recopie la note écrite par l'utilisateur.
- Les 201 tests existants continuent de passer.

## Review Focus

1. **Benchmark interrompu en cours** (Ctrl-C, panne) : le dossier d'exécution reste lisible et la relance ne doit pas réutiliser une sortie à moitié écrite. Couvert en tâche 3.
2. **Configuration sans section `raw:`** — les deux configurations actuelles : `run` démarre au parquet déjà nettoyé au lieu d'échouer. Couvert en tâche 4.
3. **Empreinte des entrées modifiée alors que la sortie existe** : l'étape est refaite, pas sautée. Couvert en tâche 3.
4. **Barrière qui refuse tout** (cas cefotaxime, PR-AUC 0,50) : la fiche se rend quand même, le verdict de refus y figure, et `run` se termine sans erreur — un refus est un résultat, pas une panne. Couvert en tâche 6.
5. **Note d'antibiotique absente** : la fiche le dit en clair et continue. Couvert en tâche 6.

---

### Task 1 : La configuration accepte les entrées brutes

**Files:**
- Modify: `src/amr/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `RawConfig(vcf: Path, csv: Path, min_carriers: int = 5, max_carriers: int = 0)` et le champ `AppConfig.raw: RawConfig | None = None`.

- [ ] **Step 1 : Écrire les tests qui échouent**

```python
def test_les_configs_existantes_se_chargent_sans_section_raw():
    for nom in ("configs/ciprofloxacin.yaml", "configs/cefotaxime.yaml"):
        assert load_config(nom).raw is None

def test_une_config_avec_raw_expose_les_chemins(tmp_path):
    # copier configs/ciprofloxacin.yaml en y ajoutant :
    #   raw: {vcf: data/raw/variants.vcf.gz, csv: data/raw/isolats.csv}
    config = load_config(chemin)
    assert config.raw.vcf == Path("data/raw/variants.vcf.gz")
    assert config.raw.min_carriers == 5
```

- [ ] **Step 2 : Lancer les tests et vérifier qu'ils échouent**

Run: `pytest tests/test_config.py -k raw -v` — Attendu : ÉCHEC, `AppConfig` n'a pas d'attribut `raw`.

- [ ] **Step 3 : Ajouter `RawConfig(StrictModel)` et `raw: RawConfig | None = None` dans `src/amr/config.py`**

Les défauts `min_carriers=5` et `max_carriers=0` reprennent ceux de `add_qrdr_snps.py`.

- [ ] **Step 4 : Lancer `pytest tests/test_config.py -v`** — Attendu : PASS.

- [ ] **Step 5 : Commit**

```bash
git add src/amr/config.py tests/test_config.py
git commit -m "feat(config): section raw optionnelle pour les entrees du nettoyage"
```

---

### Task 2 : Le dossier d'exécution

**Files:**
- Create: `src/amr/run/__init__.py`, `src/amr/run/folder.py`
- Test: `tests/test_run_folder.py`

**Interfaces:**
- Consumes: `dataset_sha256(config) -> str`, `split_sha256(config) -> str` de `amr.registry.mlflow_utils`.
- Produces: `RunFolder` (dataclass : `path`, `log_path`, `fiche_path`, `figures_dir`, `stamps_dir`) et `create_run_folder(config: AppConfig, config_path: Path, root: Path = Path("runs"), now: datetime | None = None) -> RunFolder`, plus `append_log(folder: RunFolder, ligne: str) -> None`.

- [ ] **Step 1 : Écrire les tests qui échouent**

```python
def test_le_dossier_contient_la_config_figee_et_les_empreintes(tmp_path, config_factice):
    folder = create_run_folder(config_factice, Path("configs/x.yaml"), root=tmp_path,
                               now=datetime(2026, 12, 23, 14, 5))
    assert folder.path.name == "2026-12-23-1405-ciprofloxacin"
    assert (folder.path / "config.yaml").read_text() == Path("configs/x.yaml").read_text()
    empreintes = json.loads((folder.path / "empreintes.json").read_text())
    assert set(empreintes) == {"dataset", "splits", "config"}

def test_le_journal_est_du_texte_nu(tmp_path, config_factice):
    folder = create_run_folder(config_factice, Path("configs/x.yaml"), root=tmp_path)
    append_log(folder, "etape benchmark : demarree")
    contenu = folder.log_path.read_text()
    assert "etape benchmark : demarree" in contenu
    assert "\x1b[" not in contenu  # aucun code couleur
```

- [ ] **Step 2 : Lancer `pytest tests/test_run_folder.py -v`** — Attendu : ÉCHEC, module `amr.run.folder` introuvable.

- [ ] **Step 3 : Implémenter `create_run_folder` et `append_log` dans `src/amr/run/folder.py`**

Chaque ligne du journal est préfixée de l'horodatage ISO. `now` est un paramètre pour que le test soit déterministe.

- [ ] **Step 4 : Lancer `pytest tests/test_run_folder.py -v`** — Attendu : PASS.

- [ ] **Step 5 : Commit**

```bash
git add src/amr/run tests/test_run_folder.py
git commit -m "feat(run): dossier d'execution horodate avec config figee et empreintes"
```

---

### Task 3 : La reprise après erreur

**Files:**
- Create: `src/amr/run/steps.py`
- Test: `tests/test_run_steps.py`

**Interfaces:**
- Consumes: `RunFolder` de la tâche 2.
- Produces: `empreinte_entrees(chemins: Sequence[Path]) -> str`, `doit_sauter(nom_etape: str, empreinte: str, sortie: Path, stamps_dir: Path) -> bool`, `marquer_faite(nom_etape: str, empreinte: str, stamps_dir: Path) -> None`.

- [ ] **Step 1 : Écrire les tests qui échouent**

```python
def test_premiere_execution_ne_saute_rien(tmp_path):
    assert doit_sauter("benchmark", "abc", tmp_path / "absent.csv", tmp_path) is False

def test_etape_sautee_si_sortie_presente_et_empreinte_inchangee(tmp_path):
    sortie = tmp_path / "resultat.csv"; sortie.write_text("x")
    marquer_faite("benchmark", "abc", tmp_path)
    assert doit_sauter("benchmark", "abc", sortie, tmp_path) is True

def test_empreinte_changee_refait_l_etape(tmp_path):
    sortie = tmp_path / "resultat.csv"; sortie.write_text("x")
    marquer_faite("benchmark", "abc", tmp_path)
    assert doit_sauter("benchmark", "def", sortie, tmp_path) is False

def test_sortie_disparue_refait_l_etape(tmp_path):
    # interruption en cours : le temoin existe, la sortie non
    marquer_faite("benchmark", "abc", tmp_path)
    assert doit_sauter("benchmark", "abc", tmp_path / "absent.csv", tmp_path) is False
```

- [ ] **Step 2 : Lancer `pytest tests/test_run_steps.py -v`** — Attendu : ÉCHEC.

- [ ] **Step 3 : Implémenter les trois fonctions dans `src/amr/run/steps.py`**

`empreinte_entrees` hache le contenu des fichiers, pas leur date : un `touch` ne doit pas relancer une heure de calcul. Le témoin n'est écrit qu'après succès de l'étape, et `doit_sauter` exige que la sortie existe — une interruption laisse donc l'étape à refaire.

- [ ] **Step 4 : Lancer `pytest tests/test_run_steps.py -v`** — Attendu : PASS.

- [ ] **Step 5 : Commit**

```bash
git add src/amr/run/steps.py tests/test_run_steps.py
git commit -m "feat(run): reprise par empreinte du contenu des entrees"
```

---

### Task 4 : L'enchaînement des étapes

**Files:**
- Modify: `src/amr/run/steps.py`
- Test: `tests/test_run_steps.py`

**Interfaces:**
- Consumes: tâches 1 à 3.
- Produces: `commande_nettoyage(config: AppConfig) -> list[str]`, `commande_decoupage(config: AppConfig) -> list[str]`, `lire_note(config_path: Path) -> str | None`, `enchainer(config: AppConfig, config_path: Path, folder: RunFolder) -> ChainResult` (dataclass : `etapes_faites: list[str]`, `etapes_sautees: list[str]`, `verdict_barriere: GateResult | None`).

- [ ] **Step 1 : Écrire les tests qui échouent**

```python
def test_sans_section_raw_la_chaine_demarre_au_parquet(config_sans_raw, tmp_path, monkeypatch):
    # les etapes couteuses sont remplacees par des doublures
    resultat = enchainer(config_sans_raw, Path("configs/x.yaml"), folder)
    assert "nettoyage" not in resultat.etapes_faites
    assert "benchmark" in resultat.etapes_faites

def test_la_commande_de_nettoyage_reprend_les_chemins_de_la_config(config_avec_raw):
    cmd = commande_nettoyage(config_avec_raw)
    assert cmd[:3] == [sys.executable, "-m", "amr.data.add_qrdr_snps"]
    assert "--vcf" in cmd and str(config_avec_raw.raw.vcf) in cmd
    assert "--out-parquet" in cmd and str(config_avec_raw.paths.processed) in cmd

def test_une_etape_sautee_est_notee_dans_le_journal(...):
    assert "sautee" in folder.log_path.read_text()

def test_la_note_est_lue_a_cote_de_la_config(tmp_path):
    (tmp_path / "ciprofloxacin.yaml").write_text("…")
    (tmp_path / "ciprofloxacin.md").write_text("La ciprofloxacine est une fluoroquinolone. [source]")
    assert "fluoroquinolone" in lire_note(tmp_path / "ciprofloxacin.yaml")

def test_note_absente_rend_none(tmp_path):
    (tmp_path / "cefotaxime.yaml").write_text("…")
    assert lire_note(tmp_path / "cefotaxime.yaml") is None
```

- [ ] **Step 2 : Lancer `pytest tests/test_run_steps.py -v`** — Attendu : ÉCHEC.

- [ ] **Step 3 : Implémenter `commande_nettoyage`, `commande_decoupage` et `enchainer`**

Ordre : nettoyage (seulement si `config.raw` existe), découpage, validation, benchmark, barrière, analyse multivariée, fiche. `lire_note` cherche le Markdown de même nom que la configuration, à côté d'elle, et rend `None` s'il n'existe pas — c'est la fiche qui dira que la note manque, pas la chaîne qui échouera. Les sous-processus sont lancés avec `subprocess.run(..., capture_output=True, text=True)` et leur sortie est recopiée dans le journal ; un code de retour non nul arrête la chaîne après avoir écrit le journal. `enchainer` n'appelle jamais `promote_candidate`.

- [ ] **Step 4 : Lancer `pytest tests/test_run_steps.py -v`** — Attendu : PASS.

- [ ] **Step 5 : Commit**

```bash
git add src/amr/run/steps.py tests/test_run_steps.py
git commit -m "feat(run): enchaine nettoyage, decoupage, benchmark et barriere"
```

---

### Task 5 : L'analyse multivariée

**Files:**
- Create: `src/amr/explore/__init__.py`, `src/amr/explore/structure.py`
- Test: `tests/test_structure.py`

**Interfaces:**
- Consumes: `subgroup_metrics(y_true, proba, groups, threshold, min_size=30, min_per_class=10)` de `amr.evaluation.subgroups`.
- Produces: `acp_par_lignee(frame: pd.DataFrame, groups_column: str, n_components: int = 2, seed: int = 42) -> PCAResult` (dataclass : `coordonnees: pd.DataFrame`, `variance_expliquee: np.ndarray`, `lignees: pd.Series`) et `table_lignees(frame, target, groups_column, proba, threshold) -> pd.DataFrame` avec les colonnes `lignee, n_isolats, prevalence, rappel, specificite`, et `ecrire_figure_acp(resultat: PCAResult, chemin: Path) -> None`.

- [ ] **Step 1 : Écrire les tests qui échouent**

```python
def test_l_acp_rend_deux_axes_et_une_variance_expliquee(frame_factice):
    r = acp_par_lignee(frame_factice, "mlst_group")
    assert r.coordonnees.shape == (len(frame_factice), 2)
    assert 0 < r.variance_expliquee.sum() <= 1

def test_la_table_exclut_les_lignees_trop_petites(frame_factice):
    t = table_lignees(frame_factice, "y", "mlst_group", proba, threshold=0.5)
    assert (t["n_isolats"] >= 30).all()

def test_la_table_donne_prevalence_et_rappel_par_lignee(frame_factice):
    t = table_lignees(frame_factice, "y", "mlst_group", proba, threshold=0.5)
    assert list(t.columns) == ["lignee", "n_isolats", "prevalence", "rappel", "specificite"]

def test_la_figure_est_ecrite_sur_le_fond_sombre(tmp_path, frame_factice):
    chemin = tmp_path / "acp.png"
    ecrire_figure_acp(acp_par_lignee(frame_factice, "mlst_group"), chemin)
    assert chemin.stat().st_size > 0
```

- [ ] **Step 2 : Lancer `pytest tests/test_structure.py -v`** — Attendu : ÉCHEC.

- [ ] **Step 3 : Implémenter `acp_par_lignee` et `table_lignees` dans `src/amr/explore/structure.py`**

L'ACP est une `sklearn.decomposition.PCA` sur les colonnes de variables, après retrait des colonnes de métadonnées (`sra`, `Genome.Name`, la colonne de lignée, la cible). `table_lignees` délègue le calcul par groupe à `subgroup_metrics` et ne recalcule rien lui-même. `ecrire_figure_acp` utilise matplotlib — déjà une dépendance déclarée — avec le fond `#09090b` et les marques en `#16a34a`, et son axe porte le pourcentage de variance expliquée.

- [ ] **Step 4 : Lancer `pytest tests/test_structure.py -v`** — Attendu : PASS.

- [ ] **Step 5 : Commit**

```bash
git add src/amr/explore tests/test_structure.py
git commit -m "feat(explore): ACP par lignee et table prevalence/performance"
```

---

### Task 6 : La fiche de suivi

**Files:**
- Create: `src/amr/run/fiche.py`
- Test: `tests/test_fiche.py`

**Interfaces:**
- Consumes: `ChainResult` (tâche 4), `PCAResult` et `table_lignees` (tâche 5), `baseline_gap(result) -> dict | None` de `amr.benchmark.candidate`, `GateResult` de `amr.registry.gate`.
- Produces: `rendre_fiche(config: AppConfig, resultat: ChainResult, ecart_baseline: dict | None, table: pd.DataFrame, note_antibiotique: str | None) -> str`.

- [ ] **Step 1 : Écrire les tests qui échouent**

```python
def test_la_fiche_montre_le_modele_bete_a_cote_du_modele(ecart):
    html = rendre_fiche(config, resultat, ecart_baseline=ecart, table=t, note_antibiotique="…")
    assert "0,921" in html or "0.921" in html   # PR-AUC de l'arbre de profondeur 2
    assert "profondeur 2" in html

def test_un_refus_de_la_barriere_se_rend_quand_meme(resultat_refuse):
    html = rendre_fiche(config, resultat_refuse, None, t, None)
    assert "refusé" in html

def test_note_absente_dite_en_clair(resultat):
    html = rendre_fiche(config, resultat, None, t, note_antibiotique=None)
    assert "Aucune note" in html

def test_la_fiche_reprend_les_jetons_de_la_vitrine(resultat):
    html = rendre_fiche(config, resultat, None, t, None)
    assert "#09090b" in html and "Silkscreen" in html
```

- [ ] **Step 2 : Lancer `pytest tests/test_fiche.py -v`** — Attendu : ÉCHEC.

- [ ] **Step 3 : Implémenter `rendre_fiche` dans `src/amr/run/fiche.py`**

Le HTML est produit par concaténation de chaînes, sans moteur de gabarit. Il ne contient aucune phrase sur la biologie : la seule prose libre est `note_antibiotique`, recopiée telle quelle. La légende de l'ACP dit qu'elle montre la structure de population, pas la résistance.

- [ ] **Step 4 : Lancer `pytest tests/test_fiche.py -v`** — Attendu : PASS.

- [ ] **Step 5 : Commit**

```bash
git add src/amr/run/fiche.py tests/test_fiche.py
git commit -m "feat(run): fiche de suivi en pixel art, baseline et verdict compris"
```

---

### Task 7 : La commande `amr run`

**Files:**
- Modify: `src/amr/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: tâches 1 à 6.
- Produces: la commande `run` de `amr`.

- [ ] **Step 1 : Écrire le test qui échoue**

```python
def test_run_ecrit_un_dossier_et_se_termine_sans_erreur(tmp_path, monkeypatch):
    # les etapes couteuses sont remplacees par des doublures
    res = CliRunner().invoke(app, ["run", "configs/ciprofloxacin.yaml", "--runs-dir", str(tmp_path)])
    assert res.exit_code == 0
    dossier = next(tmp_path.iterdir())
    assert (dossier / "fiche.html").exists() and (dossier / "journal.txt").exists()

def test_run_ne_promeut_jamais(monkeypatch):
    # promote_candidate remplace par une doublure qui leve si elle est appelee
    assert CliRunner().invoke(app, ["run", "configs/ciprofloxacin.yaml"]).exit_code == 0
```

- [ ] **Step 2 : Lancer `pytest tests/test_cli.py -k run -v`** — Attendu : ÉCHEC, commande inconnue.

- [ ] **Step 3 : Ajouter la commande `run(config: Path, runs_dir: Path = Path("runs"))` dans `src/amr/cli.py`**

Elle suit la forme des commandes voisines : `@app.command("run")`, `Annotated[...]` pour les options. Elle affiche l'avancement étape par étape et, à la fin, le chemin de la fiche.

- [ ] **Step 4 : Lancer `pytest tests/test_cli.py -v`** — Attendu : PASS.

- [ ] **Step 5 : Lancer la suite entière**

Run: `pytest tests/ -q` — Attendu : les 201 tests d'origine passent toujours, plus les nouveaux.

- [ ] **Step 6 : Commit**

```bash
git add src/amr/cli.py tests/test_cli.py
git commit -m "feat(cli): commande run, un geste de la donnee brute a la fiche"
```

---

## Vérification finale, sur données réelles

- [ ] Lancer `amr run configs/ciprofloxacin.yaml` en entier, chronométrer, et vérifier que la fiche produite dit la même chose que `reports/candidate.joblib`.
- [ ] Relancer la même commande : toutes les étapes doivent être sautées, en quelques secondes.
- [ ] Lancer `amr run configs/cefotaxime.yaml` et vérifier que la fiche montre un refus de la barrière sans planter.
