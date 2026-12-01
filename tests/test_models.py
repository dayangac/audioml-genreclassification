import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import build_models  # noqa: E402


def toy():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    X = rng.normal(size=(60, 8)) + 3 * np.eye(8)[y]
    return X, y


def test_covers_all_three_kinds_of_approach():
    models = build_models()
    kinds = [spec["input"] for spec in models.values()]
    assert next(iter(models)) == "Dummy (most frequent)"
    assert kinds.count("handcrafted") == 6 and kinds.count("ast") == 3


def test_only_the_mlps_use_several_seeds():
    for name, spec in build_models().items():
        assert len(spec["runs"]) == (3 if "MLP" in name else 1)


def test_final_ast_model_ignores_embedding_length():
    X, y = toy()
    model = build_models()["AST + LDA + kNN"]["runs"][0].fit(X, y)
    assert list(model.predict(X)) == list(model.predict(10 * X))
