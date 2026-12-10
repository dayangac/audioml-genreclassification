"""Zero-shot and leave-one-out accuracy on outside clips, from the cached 10 s window embeddings."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from transformers import ASTForAudioClassification

ROOT = Path(__file__).resolve().parents[1]
for sub in ("extension", "scripts", "src"):
    sys.path.insert(0, str(ROOT / sub))
import artefacts as A  # noqa: E402
from embed import MODEL_ID  # noqa: E402
from models import build_models  # noqa: E402

AUDIOSET = ["Blues", "Classical music", "Country", "Disco", "Hip hop music", "Jazz", "Heavy metal",
            "Pop music", "Reggae", "Rock music"]


def loo_accuracy(emb, y):
    model = build_models()["AST + LDA + kNN"]["runs"][0]
    return (cross_val_predict(model, emb, y, cv=LeaveOneOut()) == y).mean()


def main():
    emb = np.load(ROOT / "data/extension/clean.npz")["emb"]
    genres = [str(g) for g in np.load(ROOT / "data/gtzan/features/train.npz")["genres"]]
    split, y = [], []
    for name in ("train", "valid", "test"):
        f = np.load(ROOT / f"data/gtzan/features/{name}.npz", allow_pickle=True)
        split += [name] * len(f["paths"])
        y += list(f["labels"])
    manifest = pd.read_csv(ROOT / "data/outside/manifest.csv")
    split += ["outside"] * len(manifest)
    y += [genres.index(g) for g in manifest.genre]
    split, y = np.array(split), np.array(y)

    head = ASTForAudioClassification.from_pretrained(MODEL_ID)
    cols = A.label_indices(head.config.id2label, AUDIOSET)
    with torch.inference_mode():
        zero_shot = head.classifier.eval()(torch.from_numpy(emb).float()).numpy()[:, cols].argmax(1)
    for name in ("test", "outside"):
        print(f"zero-shot {name}: {(zero_shot[split == name] == y[split == name]).mean():.3f}")

    outside, test = np.where(split == "outside")[0], np.where(split == "test")[0]
    print(f"LOO outside: {loo_accuracy(emb[outside], y[outside]):.3f}")
    counts, rng, accs = np.bincount(y[outside], minlength=10), np.random.default_rng(0), []
    for _ in range(30):
        idx = np.concatenate([rng.choice(test[y[test] == g], counts[g], replace=False)
                              for g in range(10)])
        accs.append(loo_accuracy(emb[idx], y[idx]))
    print(f"LOO matched GTZAN test: {np.mean(accs):.3f}, 95% range {np.percentile(accs, [2.5, 97.5]).round(3)}")


if __name__ == "__main__":
    main()
