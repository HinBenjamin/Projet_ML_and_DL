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


def test_fisher_zero_cell_applies_haldane_correction_to_odds_ratio():
    X = pd.DataFrame({"rare": [1] * 100 + [0] * 100})
    y = pd.Series([1, 1] + [0] * 98 + [0] * 100)
    df = run_gwas(X, y)
    assert df.loc[0, "odds_ratio"] == pytest.approx((2.5 * 100.5) / (98.5 * 0.5))


def test_gwas_rejects_fractional_labels():
    X = pd.DataFrame({"f": [0, 1] * 50})
    y = pd.Series([0.4] * 50 + [1.2] * 50)
    with pytest.raises(ValueError):
        run_gwas(X, y)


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
