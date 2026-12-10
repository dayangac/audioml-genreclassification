"""AST AudioSet tags for outside clips and agreement of AST's genre head with the final model's errors."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import ASTForAudioClassification

ROOT = Path(__file__).resolve().parents[1]
for sub in ("extension", "scripts", "src"):
    sys.path.insert(0, str(ROOT / sub))
import artefacts as A  # noqa: E402
from embed import MODEL_ID  # noqa: E402
from models import build_models  # noqa: E402

AUDIOSET = ["Blues", "Classical music", "Country", "Disco", "Hip hop music", "Jazz", "Heavy metal",
            "Pop music", "Reggae", "Rock music"]
SPEECH = ("Speech", "Conversation", "Narration, monologue")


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
    id2 = head.config.id2label
    with torch.inference_mode():
        logits = head.classifier.eval()(torch.from_numpy(emb).float()).numpy()
    zero_shot = logits[:, A.label_indices(id2, AUDIOSET)].argmax(1)
    top3 = np.argsort(-logits, 1)[:, :3]
    pred = build_models()["AST + LDA + kNN"]["runs"][0].fit(emb[split == "train"], y[split == "train"]).predict(emb)

    outside = np.where(split == "outside")[0]
    speech = [i for i in outside if any(id2[int(t)] in SPEECH for t in top3[i])]
    keep = [i for i in outside if i not in speech]
    print(f"speech clips: {len(speech)}; outside accuracy {np.mean(pred[outside] == y[outside]):.3f} "
          f"-> {np.mean(pred[keep] == y[keep]):.3f} without them")
    for name in ("outside", "test"):
        wrong = [i for i in np.where(split == name)[0] if pred[i] != y[i]]
        print(f"{name}: {len(wrong)} errors; head agrees with prediction {sum(zero_shot[i] == pred[i] for i in wrong)}, "
              f"with label {sum(zero_shot[i] == y[i] for i in wrong)}")
    print(Counter((genres[y[i]], genres[pred[i]]) for i in np.where(split == "test")[0] if pred[i] != y[i]).most_common(5))


if __name__ == "__main__":
    main()
