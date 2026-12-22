from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from amr.monitoring.drift import compute_drift
from amr.monitoring.drift_report import report_to_dict, write_drift_report

REFERENCE = {"SNP_gyrA_Ser83Leu": 0.30, "cluster_1": 0.50}


def _report(*, drifted: bool, with_scores: bool = False):
    monitored = (
        [["SNP_gyrA_Ser83Leu"]] * 10
        if drifted
        else [["SNP_gyrA_Ser83Leu", "cluster_1"]] * 3 + [["cluster_1"]] * 2 + [[]] * 5
    )
    records = [
        {"monitored_features": features, "probability": 0.4} for features in monitored
    ]
    return compute_drift(
        REFERENCE,
        records,
        psi_threshold=0.2,
        reference_scores=np.full(20, 0.4) if with_scores else None,
    )


def test_write_creates_both_files(tmp_path: Path) -> None:
    paths = write_drift_report(_report(drifted=False), tmp_path)
    assert paths["json"] == tmp_path / "drift" / "report.json"
    assert paths["html"] == tmp_path / "drift" / "report.html"
    assert paths["json"].is_file()
    assert paths["html"].is_file()


def test_json_carries_every_field_the_dashboard_needs(tmp_path: Path) -> None:
    paths = write_drift_report(_report(drifted=True), tmp_path)
    body = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert set(body) == {
        "generated_at",
        "n_records",
        "n_usable",
        "n_monitored",
        "psi_threshold",
        "score_ks",
        "score_p_value",
        "alert",
        "drifted_features",
        "features",
    }
    assert body["alert"] is True
    assert body["n_records"] == 10
    assert "SNP_gyrA_Ser83Leu" in body["drifted_features"]
    assert {row["feature"] for row in body["features"]} == set(REFERENCE)


def test_json_is_valid_without_a_score_comparison(tmp_path: Path) -> None:
    body = report_to_dict(_report(drifted=False))
    assert body["score_ks"] is None
    assert body["score_p_value"] is None
    json.dumps(body)  # must stay serialisable


def test_html_marks_the_alert_and_the_drifted_rows(tmp_path: Path) -> None:
    paths = write_drift_report(_report(drifted=True, with_scores=True), tmp_path)
    page = paths["html"].read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert "ALERT" in page
    assert "class='drifted'" in page
    assert "SNP_gyrA_Ser83Leu" in page
    assert "KS =" in page


def test_html_says_so_when_there_is_no_drift(tmp_path: Path) -> None:
    page = write_drift_report(_report(drifted=False), tmp_path)["html"].read_text(
        encoding="utf-8"
    )
    assert "No drift above the configured threshold" in page
    assert "ALERT" not in page
    assert "not compared" in page


def test_report_overwrites_the_previous_run(tmp_path: Path) -> None:
    write_drift_report(_report(drifted=True), tmp_path)
    paths = write_drift_report(_report(drifted=False), tmp_path)
    body = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert body["alert"] is False
    assert body["drifted_features"] == []
