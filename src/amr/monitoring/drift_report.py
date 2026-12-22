from __future__ import annotations

import html
import json
from pathlib import Path

from amr.monitoring.drift import DriftReport

REPORT_DIRNAME = "drift"


def report_to_dict(report: DriftReport) -> dict[str, object]:
    return {
        "generated_at": report.generated_at,
        "n_records": report.n_records,
        "n_usable": report.n_usable,
        "n_monitored": report.n_monitored,
        "psi_threshold": report.psi_threshold,
        "score_ks": report.score_ks,
        "score_p_value": report.score_p_value,
        "alert": report.alert,
        "drifted_features": report.drifted_features,
        "features": report.features.to_dict(orient="records"),
    }


def _html(report: DriftReport) -> str:
    verdict = (
        "<p class='alert'>ALERT: the served population has moved away from the "
        "training reference.</p>"
        if report.alert
        else "<p class='ok'>No drift above the configured threshold.</p>"
    )
    score_line = (
        f"<p>Prediction scores: KS = {report.score_ks:.4f}, "
        f"p = {report.score_p_value:.4g}</p>"
        if report.score_ks is not None and report.score_p_value is not None
        else "<p>Prediction scores: not compared (no reference distribution).</p>"
    )
    rows = "\n".join(
        "<tr class='{cls}'><td>{feature}</td><td>{ref:.4f}</td>"
        "<td>{cur:.4f}</td><td>{psi:.4f}</td></tr>".format(
            cls="drifted" if row.drifted else "",
            feature=html.escape(str(row.feature)),
            ref=row.reference_rate,
            cur=row.current_rate,
            psi=row.psi,
        )
        for row in report.features.itertuples(index=False)
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AMR drift report</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
 table {{ border-collapse: collapse; margin-top: 1rem; }}
 th, td {{ border: 1px solid #ccc; padding: 0.35rem 0.7rem; text-align: right; }}
 th:first-child, td:first-child {{ text-align: left; }}
 tr.drifted {{ background: #fdecea; }}
 .alert {{ color: #a61b1b; font-weight: 600; }}
 .ok {{ color: #1b6b2f; font-weight: 600; }}
 caption {{ caption-side: bottom; padding-top: 0.8rem; color: #555; font-size: 0.9rem; }}
</style>
</head>
<body>
<h1>AMR drift report</h1>
<p>Generated {html.escape(report.generated_at)} ·
   {report.n_usable} usable of {report.n_records} prediction(s) ·
   {report.n_monitored} monitored mutation(s) ·
   PSI threshold {report.psi_threshold}</p>
{verdict}
{score_line}
<table>
<caption>PSI compares each mutation's prevalence in served isolates against the
training split. Rows above the threshold are highlighted.</caption>
<thead><tr><th>Mutation</th><th>Reference rate</th><th>Current rate</th>
<th>PSI</th></tr></thead>
<tbody>
{rows}
</tbody>
</table>
</body>
</html>
"""


def write_drift_report(report: DriftReport, reports_dir: str | Path) -> dict[str, Path]:
    """Write report.json and report.html; returns both paths."""
    target = Path(reports_dir) / REPORT_DIRNAME
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "report.json"
    html_path = target / "report.html"
    json_path.write_text(
        json.dumps(report_to_dict(report), indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    html_path.write_text(_html(report), encoding="utf-8")
    return {"json": json_path, "html": html_path}
