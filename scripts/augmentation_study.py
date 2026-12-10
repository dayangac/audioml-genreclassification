"""Final model under audio degradations, and whether training on degraded copies helps (cached 10 s embeddings)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import build_models  # noqa: E402

CACHE = ROOT / "data" / "extension"
TRAIN_AUG = ["mp3_64k", "gain_-6", "noise_20", "random_eq"]
REPORT = ["clean", "mp3_64k", "gain_-6", "random_eq", "noise_40", "noise_30", "noise_20", "noise_10"]
N_BOOT = 2000


def load():
    genres = [str(g) for g in np.load(ROOT / "data/gtzan/features/train.npz")["genres"]]
    split, y = [], []
    for name in ("train", "valid", "test"):
        f = np.load(ROOT / f"data/gtzan/features/{name}.npz", allow_pickle=True)
        split += [name] * len(f["paths"])
        y += list(f["labels"])
    manifest = pd.read_csv(ROOT / "data/outside/manifest.csv")
    split += ["outside"] * len(manifest)
    y += [genres.index(g) for g in manifest.genre]
    return np.array(split), np.array(y)


def fit(emb, y, train, names):
    X = np.concatenate([emb[n][train] for n in names])
    model = build_models()["AST + LDA + kNN"]["runs"][0]
    return model.fit(X, np.tile(y[train], len(names)))


def ci(correct, seed=0):
    rng = np.random.default_rng(seed)
    means = correct[rng.integers(len(correct), size=(N_BOOT, len(correct)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    split, y = load()
    emb = {c: np.load(CACHE / f"{c}.npz")["emb"] for c in set(REPORT + TRAIN_AUG)}
    train = split == "train"
    held = (split == "valid") | (split == "test")
    outside = split == "outside"
    models = {"clean-trained": fit(emb, y, train, ["clean"]),
              "augmented-trained": fit(emb, y, train, ["clean"] + TRAIN_AUG)}
    rows = []
    for cond in REPORT:
        row = {"condition": cond + (" (seen)" if cond in TRAIN_AUG else "")}
        for name, model in models.items():
            row[name + " valid+test"] = (model.predict(emb[cond][held]) == y[held]).mean()
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for name, model in models.items():
        ok = (model.predict(emb["clean"][outside]) == y[outside]).astype(float)
        lo, hi = ci(ok)
        print(f"{name} outside clean: {ok.mean():.3f} ({lo:.3f} to {hi:.3f})")
    a = (models["augmented-trained"].predict(emb["clean"][outside]) == y[outside]).astype(float)
    b = (models["clean-trained"].predict(emb["clean"][outside]) == y[outside]).astype(float)
    lo, hi = ci(a - b)
    print(f"outside gain from augmentation: {(a - b).mean():+.3f} ({lo:+.3f} to {hi:+.3f})")


if __name__ == "__main__":
    main()
