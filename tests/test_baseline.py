import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from baseline import dummy_row  # noqa: E402


def test_dummy_scores_the_most_frequent_training_genre():
    row = dummy_row(np.array([0, 1, 1, 2]), np.array([1, 0]), np.array([1, 1, 1, 0]))
    assert row == "| dummy (most frequent) | 0 | - | - | 0.500 | 0.750 |"


def test_dummy_ignores_validation_and_test_labels_when_choosing():
    row = dummy_row(np.array([0, 0, 1]), np.array([1, 1]), np.array([1, 1]))
    assert row.endswith("| 0.000 | 0.000 |")
