from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

from amr.data.schemas import validate_features


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values, kind="mergesort")
    ranked = p_values[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m, dtype=float)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return q


def run_gwas(
    X: pd.DataFrame,
    y: pd.Series,
    min_expected: float = 5.0,
) -> pd.DataFrame:
    validate_features(X)
    y_arr = np.asarray(y).astype(int)
    if len(X) != len(y_arr):
        raise ValueError(f"X ({len(X)} rows) and y ({len(y_arr)} rows) length mismatch")
    if not set(np.unique(y_arr)) <= {0, 1}:
        raise ValueError("y must contain only binary values (0 or 1)")
    if len(np.unique(y_arr)) < 2:
        raise ValueError("y must contain both classes")

    y_pos = y_arr == 1
    y_neg = ~y_pos
    rows: list[dict[str, object]] = []
    p_values: list[float] = []

    for feature in X.columns:
        x = X[feature].to_numpy()
        x_pos = x == 1
        x_neg = ~x_pos
        a = int(np.sum(x_pos & y_pos))
        b = int(np.sum(x_pos & y_neg))
        c = int(np.sum(x_neg & y_pos))
        d = int(np.sum(x_neg & y_neg))
        table = [[a, b], [c, d]]

        n = a + b + c + d
        row1 = a + b
        col1 = a + c
        expected = [
            [row1 * col1 / n, row1 * (n - col1) / n],
            [(n - row1) * col1 / n, (n - row1) * (n - col1) / n],
        ]
        min_expected_cell = min(min(row) for row in expected)
        if min_expected_cell >= min_expected:
            _, p_value, _, _ = chi2_contingency(table, correction=False)
        else:
            _, p_value = fisher_exact(table)

        if min(a, b, c, d) == 0:
            aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        else:
            aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        odds_ratio = (aa * dd) / (bb * cc)

        p_float = float(p_value)
        p_values.append(p_float)
        rows.append({"feature": feature, "odds_ratio": float(odds_ratio), "p_value": p_float})

    p_array = np.asarray(p_values, dtype=float)
    q_values = _benjamini_hochberg(p_array)
    p_bonferroni = np.clip(p_array * len(p_array), 0.0, 1.0)

    result = pd.DataFrame(rows)
    result["q_value"] = q_values
    result["p_bonferroni"] = p_bonferroni
    return result[["feature", "odds_ratio", "p_value", "q_value", "p_bonferroni"]]
