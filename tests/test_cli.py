from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import amr.cli as cli_module
from amr.benchmark import BenchmarkResult
from amr.cli import app
from amr.config import load_config

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")
runner = CliRunner()


def _config_file(
    tmp_path: Path,
    *,
    splits_dir: Path | None = None,
    reports_dir: Path | None = None,
    processed: Path | None = None,
) -> Path:
    data = load_config(CONFIG_PATH).model_dump(mode="json")
    data["paths"]["splits_dir"] = str(splits_dir or tmp_path / "splits")
    data["paths"]["reports_dir"] = str(reports_dir or tmp_path / "reports")
    if processed is not None:
        data["paths"]["processed"] = str(processed)
    path = tmp_path / "cipro.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _write_splits(splits_dir: Path) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        X = pd.DataFrame(rng.integers(0, 2, size=(60, 3)), columns=["f0", "f1", "f2"])
        y = pd.Series(
            ((X["f0"].to_numpy() + rng.integers(0, 2, size=60)) > 0).astype(int),
            name="y",
        )
        meta = pd.DataFrame(
            {
                "sra": [f"{split}{i}" for i in range(60)],
                "mlst_group": ["g1"] * 30 + ["g2"] * 30,
                "split": split,
                "y": y,
            }
        )
        X.to_parquet(splits_dir / f"X_{split}.parquet")
        y.to_frame().to_parquet(splits_dir / f"y_{split}.parquet")
        meta.to_parquet(splits_dir / f"metadata_{split}.parquet")


def test_cli_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("validate-data", "benchmark", "promote", "gwas-report"):
        assert command in result.stdout


def test_validate_data_input_csv(tmp_path: Path) -> None:
    config_path = _config_file(tmp_path)
    csv_path = tmp_path / "features.csv"
    pd.DataFrame({"f0": [0, 1, 0], "f1": [1, 0, 1]}).to_csv(csv_path, index=False)
    result = runner.invoke(
        app,
        ["validate-data", "--config", str(config_path), "--input", str(csv_path)],
    )
    assert result.exit_code == 0, result.output
    report = (tmp_path / "reports" / "validation.md").read_text(encoding="utf-8")
    assert "Rows: 3" in report
    assert "Features: 2" in report
    assert "Binary features: yes" in report


def test_validate_data_rejects_non_binary_input(tmp_path: Path) -> None:
    config_path = _config_file(tmp_path)
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame({"f0": [0, 2]}).to_csv(csv_path, index=False)
    result = runner.invoke(
        app,
        ["validate-data", "--config", str(config_path), "--input", str(csv_path)],
    )
    assert result.exit_code == 1
    assert "Validation failed" in result.output


def test_validate_data_splits(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    _write_splits(splits_dir)
    config_path = _config_file(tmp_path, splits_dir=splits_dir)
    result = runner.invoke(app, ["validate-data", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    report = (tmp_path / "reports" / "validation.md").read_text(encoding="utf-8")
    assert "| train | 60 | 3 |" in report
    assert "Splits SHA-256:" in report


def test_gwas_report_command(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    _write_splits(splits_dir)
    config_path = _config_file(tmp_path, splits_dir=splits_dir)
    result = runner.invoke(app, ["gwas-report", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    reports_dir = tmp_path / "reports"
    assert (reports_dir / "gwas_results.csv").is_file()
    assert (reports_dir / "top20.md").is_file()
    assert (reports_dir / "manhattan.png").is_file()
    assert "Top hit:" in result.output


def test_benchmark_command_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = _config_file(tmp_path)
    fake_result = BenchmarkResult(
        folds=pd.DataFrame({"family": ["lasso"], "fold": [0]}),
        summary=pd.DataFrame({"family": ["lasso"], "pr_auc_mean": [0.9]}),
        winner="lasso",
        calibration_method="sigmoid",
    )
    calls: dict[str, Any] = {}

    def fake_load_splits(cfg: Any) -> object:
        return object()

    def fake_run_benchmark(cfg: Any, splits: Any) -> BenchmarkResult:
        calls["dataset"] = cfg.dataset
        return fake_result

    def fake_select_winner(result: BenchmarkResult) -> str:
        return result.winner

    def fake_train_candidate(
        cfg: Any, splits: Any, *, family: str, calibration_method: str
    ) -> object:
        calls["family"] = family
        calls["calibration_method"] = calibration_method
        return object()

    def fake_log_benchmark(cfg: Any, result: BenchmarkResult, *, config_path: Any) -> str:
        return "bench-run-id"

    def fake_log_candidate(cfg: Any, candidate: Any, *, benchmark_run_id: str) -> tuple[str, int]:
        calls["benchmark_run_id"] = benchmark_run_id
        return "candidate-run-id", 7

    def fake_save_candidate(candidate: Any, path: str | Path) -> Path:
        target = Path(path)
        target.write_bytes(b"artifact")
        return target

    monkeypatch.setattr(cli_module, "_load_splits", fake_load_splits)
    monkeypatch.setattr(cli_module, "run_benchmark", fake_run_benchmark)
    monkeypatch.setattr(cli_module, "select_winner", fake_select_winner)
    monkeypatch.setattr(cli_module, "train_candidate", fake_train_candidate)
    monkeypatch.setattr(cli_module, "log_benchmark", fake_log_benchmark)
    monkeypatch.setattr(cli_module, "log_candidate", fake_log_candidate)
    monkeypatch.setattr(cli_module, "save_candidate", fake_save_candidate)

    result = runner.invoke(app, ["benchmark", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert calls["dataset"] == "ciprofloxacin"
    assert calls["family"] == "lasso"
    assert calls["calibration_method"] == "sigmoid"
    assert calls["benchmark_run_id"] == "bench-run-id"
    assert "bench-run-id" in result.output
    assert "candidate-run-id" in result.output
    assert "model version: 7" in result.output
    reports = tmp_path / "reports"
    assert (reports / "benchmark_summary.csv").is_file()
    assert (reports / "benchmark_folds.csv").is_file()
    assert (reports / "candidate.joblib").read_bytes() == b"artifact"


def _gate_result(passed: bool) -> Any:
    from amr.registry.gate import GateCheck, GateResult

    check = GateCheck(
        name="pr_auc",
        value=0.60 if not passed else 0.96,
        bound=0.90,
        direction="min",
        passed=passed,
        reason=(
            "PASS pr_auc: 0.9600 >= 0.9000" if passed else "FAIL pr_auc: 0.6000 is not >= 0.9000"
        ),
    )
    return GateResult(passed=passed, checks=(check,))


def test_cli_promote_reports_version_when_gate_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from amr.registry.promote import PromotionResult

    config_path = _config_file(tmp_path)
    calls: dict[str, Any] = {}

    def fake_promote(run_id: str, cfg: Any, *, alias: str = "production") -> Any:
        calls["run_id"] = run_id
        calls["alias"] = alias
        return PromotionResult(
            promoted=True, version=3, gate=_gate_result(True), benchmark_run_id="b1"
        )

    monkeypatch.setattr(cli_module, "promote_candidate", fake_promote)
    result = runner.invoke(app, ["promote", "--run-id", "r1", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert calls == {"run_id": "r1", "alias": "production"}
    assert "PASS pr_auc" in result.output
    assert "version 3" in result.output


def test_cli_promote_exits_nonzero_when_gate_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from amr.registry.promote import PromotionResult

    config_path = _config_file(tmp_path)

    def fake_promote(run_id: str, cfg: Any, *, alias: str = "production") -> Any:
        return PromotionResult(
            promoted=False, version=4, gate=_gate_result(False), benchmark_run_id="b1"
        )

    monkeypatch.setattr(cli_module, "promote_candidate", fake_promote)
    result = runner.invoke(app, ["promote", "--run-id", "r1", "--config", str(config_path)])
    assert result.exit_code == 1
    assert "FAIL pr_auc" in result.output
    assert "unchanged" in result.output


def test_cli_promote_exits_nonzero_when_run_is_not_a_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from amr.registry.promote import PromotionError

    config_path = _config_file(tmp_path)

    def fake_promote(run_id: str, cfg: Any, *, alias: str = "production") -> Any:
        raise PromotionError("Run r1 is not tagged role=candidate")

    monkeypatch.setattr(cli_module, "promote_candidate", fake_promote)
    result = runner.invoke(app, ["promote", "--run-id", "r1", "--config", str(config_path)])
    assert result.exit_code == 1
    assert "Promotion refused" in result.output


def _bundle(threshold: float = 0.5) -> Any:
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    from amr.benchmark.candidate import Candidate
    from amr.evaluation.calibration import ProbabilityCalibrator
    from amr.serving.bundle import ProductionBundle

    X = pd.DataFrame({"f0": [0, 1, 0, 1], "f1": [0, 1, 1, 0]})
    y = np.array([0, 1, 0, 1])
    model = LogisticRegression(max_iter=1000).fit(X, y)
    calibrator = ProbabilityCalibrator("sigmoid").fit(model.predict_proba(X)[:, 1], y)
    candidate = Candidate(
        family="lasso",
        seed=42,
        calibration_method="sigmoid",
        model=model,
        calibrator=calibrator,
        threshold=threshold,
        feature_schema=["f0", "f1"],
        val_metrics={},
        test_metrics={},
        test_ci={},
        subgroups=pd.DataFrame(),
        shap_global=pd.DataFrame(),
        config_hash="c" * 64,
        dataset_sha256="d" * 64,
        split_sha256="s" * 64,
    )
    return ProductionBundle(
        candidate=candidate,
        model_name="ciprofloxacin-resistance",
        version=2,
        alias="production",
        run_id="run-1",
    )


def test_cli_predict_reports_probability_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _config_file(tmp_path)
    mutations = tmp_path / "isolate.txt"
    mutations.write_text("f0\n", encoding="utf-8")
    monkeypatch.setattr(
        cli_module, "load_production_bundle", lambda cfg, alias="production": _bundle()
    )
    result = runner.invoke(
        app, ["predict", "--input", str(mutations), "--config", str(config_path)]
    )
    assert result.exit_code == 0, result.output
    assert "Probability of resistance:" in result.output
    assert "ciprofloxacin-resistance v2" in result.output


def test_cli_predict_refuses_mutations_outside_the_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _config_file(tmp_path)
    mutations = tmp_path / "isolate.txt"
    mutations.write_text("f0\nnot_in_schema\n", encoding="utf-8")
    monkeypatch.setattr(
        cli_module, "load_production_bundle", lambda cfg, alias="production": _bundle()
    )
    result = runner.invoke(
        app, ["predict", "--input", str(mutations), "--config", str(config_path)]
    )
    assert result.exit_code == 1
    assert "absent from the model schema" in result.output


def test_cli_predict_refuses_a_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _config_file(tmp_path)
    result = runner.invoke(
        app,
        ["predict", "--input", str(tmp_path / "nope.txt"), "--config", str(config_path)],
    )
    assert result.exit_code == 1
    assert "Prediction failed" in result.output


def test_cli_serve_passes_host_and_port_to_uvicorn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    import amr.serving.app as app_module

    # The fake bundle carries placeholder hashes, so point the config at data
    # that does not exist: verify_bundle_data then has nothing to compare.
    config_path = _config_file(tmp_path, processed=tmp_path / "absent.parquet")
    calls: dict[str, Any] = {}

    monkeypatch.setattr(
        app_module, "load_production_bundle", lambda cfg, alias="production": _bundle()
    )
    monkeypatch.setattr(uvicorn, "run", lambda api, host, port: calls.update(host=host, port=port))
    result = runner.invoke(
        app,
        ["serve", "--config", str(config_path), "--host", "0.0.0.0", "--port", "9123"],
    )
    assert result.exit_code == 0, result.output
    assert calls == {"host": "0.0.0.0", "port": 9123}


def test_dashboard_command_launches_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        calls.append(cmd)

    monkeypatch.setattr("subprocess.run", fake_run)
    result = runner.invoke(app, ["dashboard", "--port", "9999"])
    assert result.exit_code == 0, result.output
    assert calls, "streamlit was never launched"
    assert calls[0][1:4] == ["-m", "streamlit", "run"]
    assert calls[0][4].endswith("dashboard.py")
    assert "9999" in calls[0]


# --- La commande run --------------------------------------------------------


def _doublures_run(monkeypatch, pr_auc: float = 0.95):
    """Remplace par des doublures tout ce qui coûterait une heure."""
    import amr.run.steps as etapes

    class _Candidat:
        threshold = 0.5
        subgroups = pd.DataFrame(
            {
                "group": ["ST131"],
                "n": [160],
                "n_positive": [67],
                "recall": [0.95],
                "specificity": [0.99],
            }
        )

    class _Issue:
        summary = pd.DataFrame(
            [{"family": "lasso", "seed": 42, "pr_auc_mean": pr_auc,
              "brier_mean": 0.02, "recall_mean": 0.93, "f1_mean": 0.93}]
        )
        folds = pd.DataFrame([{"fold": 0}])
        calibration_method = "sigmoid"

    monkeypatch.setattr(etapes, "load_splits", lambda cfg: object())
    monkeypatch.setattr(etapes, "run_benchmark", lambda cfg, splits: _Issue())
    monkeypatch.setattr(etapes, "select_winner", lambda result: "lasso")
    monkeypatch.setattr(etapes, "train_candidate", lambda *a, **k: _Candidat())
    monkeypatch.setattr(etapes, "load_candidate", lambda chemin: _Candidat())
    monkeypatch.setattr(etapes, "save_candidate", lambda cand, chemin: None)
    monkeypatch.setattr(etapes, "baseline_gap", lambda result: None)
    monkeypatch.setattr(etapes, "_lancer", lambda cmd, folder, etape: None)
    monkeypatch.setattr(etapes, "_analyse", lambda config, folder: (None, None, None))


def test_run_ecrit_un_dossier_et_se_termine_sans_erreur(tmp_path, monkeypatch):
    config = _config_file(tmp_path, processed=tmp_path / "donnees.parquet")
    (tmp_path / "donnees.parquet").write_bytes(b"pas un vrai parquet")
    (tmp_path / "splits").mkdir(exist_ok=True)
    _doublures_run(monkeypatch)

    resultat = runner.invoke(
        app, ["run", "--config", str(config), "--runs-dir", str(tmp_path / "runs")]
    )

    assert resultat.exit_code == 0, resultat.output
    dossier = next((tmp_path / "runs").glob("20*"))
    assert (dossier / "fiche.html").exists()
    assert (dossier / "journal.txt").exists()
    assert (dossier / "config.yaml").exists()


def test_run_ne_promeut_jamais(tmp_path, monkeypatch):
    config = _config_file(tmp_path, processed=tmp_path / "donnees.parquet")
    (tmp_path / "donnees.parquet").write_bytes(b"pas un vrai parquet")
    (tmp_path / "splits").mkdir(exist_ok=True)
    _doublures_run(monkeypatch)

    def _interdit(*a, **k):
        raise AssertionError("run ne doit jamais promouvoir")

    monkeypatch.setattr(cli_module, "promote_candidate", _interdit)

    resultat = runner.invoke(
        app, ["run", "--config", str(config), "--runs-dir", str(tmp_path / "runs")]
    )

    assert resultat.exit_code == 0, resultat.output


def test_run_sort_sans_erreur_quand_la_barriere_refuse(tmp_path, monkeypatch):
    # Un refus est un resultat, pas une panne.
    config = _config_file(tmp_path, processed=tmp_path / "donnees.parquet")
    (tmp_path / "donnees.parquet").write_bytes(b"pas un vrai parquet")
    (tmp_path / "splits").mkdir(exist_ok=True)
    _doublures_run(monkeypatch, pr_auc=0.50)

    resultat = runner.invoke(
        app, ["run", "--config", str(config), "--runs-dir", str(tmp_path / "runs")]
    )

    assert resultat.exit_code == 0, resultat.output
    dossier = next((tmp_path / "runs").glob("20*"))
    assert "refusé" in (dossier / "fiche.html").read_text(encoding="utf-8")


def test_run_signale_l_echec_d_une_etape(tmp_path, monkeypatch):
    config = _config_file(tmp_path, processed=tmp_path / "donnees.parquet")
    (tmp_path / "donnees.parquet").write_bytes(b"pas un vrai parquet")
    (tmp_path / "splits").mkdir(exist_ok=True)
    _doublures_run(monkeypatch)
    import amr.run.steps as etapes

    def _echoue(cmd, folder, etape):
        raise etapes.EtapeError("decoupage a echoue (code 1)")

    monkeypatch.setattr(etapes, "_lancer", _echoue)

    resultat = runner.invoke(
        app, ["run", "--config", str(config), "--runs-dir", str(tmp_path / "runs")]
    )

    assert resultat.exit_code == 1
    # Le journal doit survivre a l'echec, c'est tout son interet.
    dossier = next((tmp_path / "runs").glob("20*"))
    assert (dossier / "journal.txt").exists()
