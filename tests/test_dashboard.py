"""The dashboard's only arithmetic: rebuilding a confusion matrix."""

from amr.dashboard import _matrix_from_counts, _matrix_from_rates


def test_matrix_from_rates_recovers_the_counts():
    # ST405 of the shipped artifact: 68 isolats, 28 résistants.
    frame = _matrix_from_rates(68, 28, recall=22 / 28, specificity=39 / 40)
    assert frame.to_numpy().tolist() == [[39, 1], [6, 22]]


def test_matrix_from_counts_needs_all_four():
    assert _matrix_from_counts({"recall": 0.9}) is None
    frame = _matrix_from_counts({"tp": 140.0, "fn": 14.0, "fp": 4.0, "tn": 771.0})
    assert frame is not None
    assert frame.to_numpy().tolist() == [[771, 4], [14, 140]]
