from __future__ import annotations

from pathlib import Path
from typing import Annotated

import mlflow
import pandas as pd
import typer

from amr.benchmark import (
    baseline_gap,
    run_benchmark,
    save_candidate,
    select_winner,
    train_candidate,
)
from amr.config import load_config
from amr.data.loader import load_splits as _load_splits
from amr.data.schemas import validate_features
from amr.gwas.association import run_gwas
from amr.gwas.report import write_gwas_report
from amr.monitoring.drift import (
    DriftInputError,
    compute_drift,
    reference_rates_from_frame,
)
from amr.monitoring.drift_report import write_drift_report
from amr.monitoring.prediction_log import read_predictions
from amr.registry import log_benchmark, log_candidate
from amr.registry.mlflow_utils import dataset_sha256, split_sha256
from amr.registry.promote import PromotionError, promote_candidate
from amr.run.folder import create_run_folder
from amr.run.steps import EtapeError, enchainer
from amr.serving.bundle import (
    BundleError,
    load_production_bundle,
    monitored_features,
)
from amr.serving.ingest import IngestError, read_mutation_list, unknown_features
from amr.serving.schemas import features_to_frame

app = typer.Typer(help="AMR Intelligence Platform CLI")


def _write_report(reports_dir: Path, text: str) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "validation.md"
    path.write_text(text, encoding="utf-8")
    return path


@app.command("validate-data")
def validate_data(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/ciprofloxacin.yaml"),
    input_path: Annotated[Path | None, typer.Option("--input", "-i")] = None,
) -> None:
    """Validate configured splits or an imported CSV/Parquet feature table."""
    try:
        cfg = load_config(config)
        reports_dir = Path(cfg.paths.reports_dir)
        if input_path is None:
            splits = _load_splits(cfg)
            lines = [
                "# Data validation report",
                "",
                f"- Source: splits `{cfg.paths.splits_dir}`",
                f"- Dataset SHA-256: `{dataset_sha256(cfg)}`",
                f"- Splits SHA-256: `{split_sha256(cfg)}`",
                "",
                "| split | rows | features | resistant | prevalence |",
                "|---|---:|---:|---:|---:|",
            ]
            for name, part in (
                ("train", splits.train),
                ("val", splits.val),
                ("test", splits.test),
            ):
                rows = len(part.X)
                positives = int(part.y.sum())
                lines.append(
                    f"| {name} | {rows} | {part.X.shape[1]} | {positives} | "
                    f"{positives / rows * 100:.1f} % |"
                )
            report = "\n".join(lines) + "\n"
            typer.echo(
                "Validated splits: "
                f"train={len(splits.train.X)}, val={len(splits.val.X)}, "
                f"test={len(splits.test.X)}"
            )
        else:
            suffix = input_path.suffix.lower()
            if suffix == ".csv":
                frame = pd.read_csv(input_path)
            elif suffix == ".parquet":
                frame = pd.read_parquet(input_path)
            else:
                raise ValueError("--input must be a .csv or .parquet file")
            validate_features(frame)
            report = (
                "\n".join(
                    [
                        "# Data validation report",
                        "",
                        f"- Source: `{input_path}`",
                        f"- Rows: {len(frame)}",
                        f"- Features: {frame.shape[1]}",
                        f"- Missing values: {int(frame.isna().sum().sum())}",
                        "- Binary features: yes",
                    ]
                )
                + "\n"
            )
            typer.echo(f"Validated {len(frame)} rows x {frame.shape[1]} features")
        out = _write_report(reports_dir, report)
        typer.echo(f"Report written to {out}")
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Validation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("benchmark")
def benchmark(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/ciprofloxacin.yaml"),
    tracking_uri: Annotated[str | None, typer.Option("--tracking-uri")] = None,
) -> None:
    """Run nested grouped CV, train the candidate, and log everything to MLflow."""
    cfg = load_config(config)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
    splits = _load_splits(cfg)
    result = run_benchmark(cfg, splits)
    winner = select_winner(result)
    candidate = train_candidate(
        cfg,
        splits,
        family=winner,
        calibration_method=result.calibration_method,
    )
    benchmark_run_id = log_benchmark(cfg, result, config_path=config)
    candidate_run_id, version = log_candidate(cfg, candidate, benchmark_run_id=benchmark_run_id)
    reports_dir = Path(cfg.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    result.summary.to_csv(reports_dir / "benchmark_summary.csv", index=False)
    result.folds.to_csv(reports_dir / "benchmark_folds.csv", index=False)
    save_candidate(candidate, reports_dir / "candidate.joblib")
    typer.echo(f"Winner: {winner} (calibration={result.calibration_method})")
    gap = baseline_gap(result)
    if gap is not None:
        pr_best, pr_base = gap["pr_auc_mean"]
        f1_best, f1_base = gap["f1_mean"]
        typer.echo(
            f"Baseline (depth-2 tree): PR-AUC {pr_base:.4f} vs {pr_best:.4f} "
            f"({pr_best - pr_base:+.4f}) | F1 {f1_base:.4f} vs {f1_best:.4f} "
            f"({f1_best - f1_base:+.4f})"
        )
        if f1_best - f1_base < 0.05:
            typer.echo(
                "  Three comparisons come close. Before shipping the pipeline, "
                "test a rule built from domain knowledge: it may match it exactly.",
                err=True,
            )
    typer.echo(f"Benchmark run: {benchmark_run_id}")
    typer.echo(f"Candidate run: {candidate_run_id} | model version: {version}")


@app.command("run")
def run(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/ciprofloxacin.yaml"),
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Run the whole chain for one target and write a run folder.

    Never promotes: the gate is evaluated and reported, putting a model in
    production stays a deliberate `amr promote`.
    """
    cfg = load_config(config)
    folder = create_run_folder(cfg, config, root=runs_dir)
    typer.echo(f"Dossier d'execution : {folder.path}")
    try:
        resultat = enchainer(cfg, config, folder)
    except EtapeError as exc:
        typer.echo(f"Echec : {exc}", err=True)
        typer.echo(f"Journal : {folder.log_path}", err=True)
        raise typer.Exit(code=1) from exc

    for etape in resultat.etapes_faites:
        typer.echo(f"  faite   {etape}")
    for etape in resultat.etapes_sautees:
        typer.echo(f"  sautee  {etape} (deja a jour)")
    verdict = resultat.verdict_barriere
    if verdict is not None:
        typer.echo("Barriere : " + ("franchie" if verdict.passed else "refusee"))
        if not verdict.passed:
            typer.echo(
                "  Rien n'a ete promu. Un refus est un resultat : lisez la fiche.",
                err=True,
            )
    typer.echo(f"Fiche : {folder.fiche_path}")
    typer.echo(f"Journal : {folder.log_path}")


@app.command("promote")
def promote(
    run_id: Annotated[str, typer.Option("--run-id", "-r")],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/ciprofloxacin.yaml"),
    tracking_uri: Annotated[str | None, typer.Option("--tracking-uri")] = None,
    alias: Annotated[str, typer.Option("--alias")] = "production",
) -> None:
    """Promote a candidate run to `--alias` if its CV metrics clear the gate."""
    cfg = load_config(config)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
    try:
        result = promote_candidate(run_id, cfg, alias=alias)
    except PromotionError as exc:
        typer.echo(f"Promotion refused: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(result.gate.summary())
    if not result.promoted:
        typer.echo(
            f"Gate failed on {len(result.gate.failures)} check(s): alias {alias!r} unchanged",
            err=True,
        )
        raise typer.Exit(code=1)
    typer.echo(f"Promoted {cfg.registry.model_name} version {result.version} to {alias}")


@app.command("predict")
def predict(
    input_path: Annotated[Path, typer.Option("--input", "-i")],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/ciprofloxacin.yaml"),
    alias: Annotated[str, typer.Option("--alias")] = "production",
) -> None:
    """Predict resistance for one isolate from a file of mutation names."""
    cfg = load_config(config)
    try:
        features = read_mutation_list(input_path)
        bundle = load_production_bundle(cfg, alias=alias)
    except (IngestError, BundleError) as exc:
        typer.echo(f"Prediction failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    unknown = unknown_features(features, bundle.feature_schema)
    if unknown:
        typer.echo(
            f"{len(unknown)} mutation(s) absent from the model schema, first: {unknown[:5]}",
            err=True,
        )
        raise typer.Exit(code=1)

    frame = features_to_frame(features, bundle.feature_schema)
    probability = float(bundle.candidate.predict_proba(frame)[0])
    label = int(probability >= bundle.threshold)
    typer.echo(f"Mutations recognised: {len(features)}")
    typer.echo(f"Probability of resistance: {probability:.4f}")
    typer.echo(f"Threshold: {bundle.threshold:.4f}")
    typer.echo(f"Prediction: {'resistant' if label else 'susceptible'}")
    typer.echo(f"Model: {bundle.model_name} v{bundle.version} ({alias})")


@app.command("serve")
def serve(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/ciprofloxacin.yaml"),
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
    alias: Annotated[str, typer.Option("--alias")] = "production",
) -> None:
    """Serve the production model over HTTP."""
    import uvicorn

    from amr.serving.app import create_app

    cfg = load_config(config)
    try:
        api = create_app(cfg, alias=alias)
    except BundleError as exc:
        typer.echo(f"Cannot start: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    uvicorn.run(api, host=host, port=port)


@app.command("drift-report")
def drift_report(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/ciprofloxacin.yaml"),
    alias: Annotated[str, typer.Option("--alias")] = "production",
) -> None:
    """Compare served predictions against the training reference."""
    cfg = load_config(config)
    try:
        bundle = load_production_bundle(cfg, alias=alias)
    except BundleError as exc:
        typer.echo(f"Drift report failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    features = monitored_features(bundle, cfg.drift.top_n_features)
    if not features:
        typer.echo(
            "The production model carries no SHAP ranking, so there is nothing "
            "to monitor. Re-run `amr benchmark` with an explainable family.",
            err=True,
        )
        raise typer.Exit(code=1)

    records = read_predictions(cfg.paths.predictions_log)
    try:
        splits = _load_splits(cfg)
        reference = reference_rates_from_frame(splits.train.X, features)
        report = compute_drift(
            reference,
            records,
            psi_threshold=cfg.drift.psi_threshold,
            reference_scores=bundle.candidate.predict_proba(splits.val.X),
        )
    except (DriftInputError, FileNotFoundError, ValueError) as exc:
        typer.echo(f"Drift report failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    paths = write_drift_report(report, cfg.paths.reports_dir)
    typer.echo(
        f"{report.n_records} prediction(s) against {report.n_monitored} monitored mutation(s)"
    )
    if report.score_ks is not None:
        typer.echo(f"Score KS: {report.score_ks:.4f} (p={report.score_p_value:.4g})")
    if report.alert:
        typer.echo(f"ALERT: drifted mutations: {report.drifted_features[:5]}", err=True)
    else:
        typer.echo("No drift above the configured threshold")
    typer.echo(f"Report written to {paths['html']} and {paths['json']}")


@app.command("gwas-report")
def gwas_report(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/ciprofloxacin.yaml"),
) -> None:
    """Run train-only GWAS and write CSV/Manhattan/top20 report artifacts."""
    cfg = load_config(config)
    splits = _load_splits(cfg)
    results = run_gwas(splits.train.X, splits.train.y)
    out = write_gwas_report(results, Path(cfg.paths.reports_dir))
    top = results.sort_values("p_value", kind="mergesort").iloc[0]
    typer.echo(f"Top hit: {top['feature']} (OR={top['odds_ratio']:.3g}, p={top['p_value']:.3g})")
    typer.echo(f"GWAS report written to {out}")


@app.command("dashboard")
def dashboard(
    port: Annotated[int, typer.Option("--port")] = 8501,
) -> None:
    """Open the read-only dashboard in a browser."""
    import subprocess
    import sys

    module = Path(__file__).parent / "dashboard.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(module), "--server.port", str(port)],
        check=True,
    )


def main() -> None:
    app()
