import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluation as E  # noqa: E402

Y = np.array([0, 0, 1, 1])


def test_scores_are_macro_averaged_over_classes():
    s = E.scores(Y, np.array([[0, 0, 0, 1]]))
    assert s["accuracy"] == pytest.approx(0.75)
    assert s["precision"] == pytest.approx((2 / 3 + 1) / 2)
    assert s["recall"] == pytest.approx(0.75)
    assert s["f1"] == pytest.approx((0.8 + 2 / 3) / 2)


def test_scores_average_over_runs():
    s = E.scores(Y, np.array([Y, 1 - Y]))
    assert s["accuracy"] == pytest.approx(0.5)


def test_never_predicted_class_counts_as_zero_precision():
    s = E.scores(Y, np.array([[0, 0, 0, 0]]))
    assert s["precision"] == pytest.approx(0.25)


def test_interval_of_a_perfect_model_is_one():
    assert E.accuracy_ci(Y, np.array([Y])) == (1.0, 1.0)


def test_interval_surrounds_the_accuracy_and_repeats_with_the_seed():
    y = np.zeros(100, dtype=int)
    preds = np.array([[0] * 70 + [1] * 30])
    lo, hi = E.accuracy_ci(y, preds)
    assert 0.55 < lo < 0.70 < hi < 0.85
    assert E.accuracy_ci(y, preds) == (lo, hi)


def test_difference_between_identical_models_is_zero():
    preds = np.array([[0, 1, 1, 1]])
    assert E.accuracy_diff_ci(Y, preds, preds) == (0.0, 0.0, 0.0)


def test_difference_is_first_model_minus_second():
    diff, lo, hi = E.accuracy_diff_ci(Y, np.array([Y]), np.array([1 - Y]))
    assert (diff, lo, hi) == (1.0, 1.0, 1.0)


def test_difference_compares_the_same_resampled_clips():
    y = np.zeros(50, dtype=int)
    worse = np.array([[1] * 10 + [0] * 40])
    better = np.array([[1] * 9 + [0] * 41])
    diff, lo, hi = E.accuracy_diff_ci(y, better, worse)
    # the two disagree on one clip, so the difference can never be negative
    assert diff == pytest.approx(0.02)
    assert lo >= 0.0 and hi > 0.0


def test_mistakes_lists_only_wrong_clips():
    rows = E.mistakes(["a.wav", "b.wav"], np.array([0, 1]), np.array([0, 0]), ["blues", "jazz"])
    assert rows == [{"path": "b.wav", "true": "jazz", "predicted": "blues"}]


def test_per_genre_covers_genres_absent_from_the_predictions():
    t = E.per_genre(Y, np.array([0, 0, 0, 0]), ["blues", "jazz", "rock"])
    assert list(t.index) == ["blues", "jazz", "rock"]
    assert list(t["clips"]) == [2, 2, 0]
    assert t.loc["jazz", "recall"] == 0.0


def test_best_on_validation_ignores_test_scores():
    results = {"a": {"valid": 0.9, "test": 0.1}, "b": {"valid": 0.8, "test": 0.99}}
    assert E.best_on_validation(results) == "a"
