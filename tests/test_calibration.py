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


def test_select_calibrator_scores_on_held_out_data():
    y_fit, p_fit = _overconfident_sample(seed=0, n=1000)
    y_eval, p_eval = _overconfident_sample(seed=1, n=1000)
    cal, briers = select_calibrator(y_fit, p_fit, y_eval=y_eval, proba_eval=p_eval)
    for method in ("sigmoid", "isotonic"):
        fitted = ProbabilityCalibrator(method).fit(p_fit, y_fit)
        expected = brier_score_loss(y_eval, fitted.transform(p_eval))
        assert briers[method] == pytest.approx(expected)
    assert briers[cal.method] == min(briers.values())


def test_select_calibrator_requires_both_eval_arrays():
    y, raw = _overconfident_sample(n=100)
    with pytest.raises(ValueError):
        select_calibrator(y, raw, y_eval=y)


def test_calibrator_joblib_roundtrip(tmp_path):
    y, raw = _overconfident_sample()
    cal = select_calibrator(y, raw)[0]
    path = tmp_path / "cal.joblib"
    joblib.dump(cal, path)
    loaded = joblib.load(path)
    assert np.allclose(cal.transform(raw[:50]), loaded.transform(raw[:50]))


def test_calibrator_rejects_fractional_labels():
    with pytest.raises(ValueError):
        ProbabilityCalibrator("sigmoid").fit(np.array([0.2, 0.8]), [0.4, 1.2])


def test_calibrator_single_class_raises():
    with pytest.raises(ValueError):
        ProbabilityCalibrator("sigmoid").fit(np.array([0.1, 0.9]), [1, 1])


def test_reliability_curve_data_lengths():
    y, raw = _overconfident_sample(n=500)
    pred, true = reliability_curve_data(y, raw, n_bins=5)
    assert len(pred) == len(true) <= 5
