import sys
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

import embed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluation as E  # noqa: E402
from models import build_models  # noqa: E402

DATA = ROOT / "data" / "gtzan"
OUTSIDE = ROOT / "data" / "outside"
OUT = ROOT / "outputs" / "evaluation"
DUMMY = "Dummy (most frequent)"
COLOURS = {"dummy": "#8a8a86", "handcrafted": "#eb6834", "ast": "#2a78d6"}


def load_split(split):
    feat = np.load(DATA / "features" / f"{split}.npz")
    ast = np.load(DATA / "embeddings" / f"ast_{split}.npz")
    assert list(ast["paths"]) == list(feat["paths"]), f"embeddings out of date for {split}"
    return {"handcrafted": feat["summary"], "ast": ast["emb"].mean(axis=1), "y": feat["labels"],
            "paths": [str(p) for p in feat["paths"]], "genres": [str(g) for g in feat["genres"]]}


def fit_and_predict(spec, data):
    x = spec["input"]
    for model in spec["runs"]:
        model.fit(data["train"][x], data["train"]["y"])
    return {split: np.array([m.predict(d[x]) for m in spec["runs"]]) for split, d in data.items()}


def embed_files(paths):
    """mean AST embedding per file, prepared the same way as the GTZAN clips"""
    model = embed.load_model("mps" if torch.backends.mps.is_available() else "cpu")
    rows = []
    with torch.no_grad():
        for path in paths:
            y, _ = librosa.load(path, sr=embed.SR, mono=True)
            rows.append(model(embed.windows(y, embed.SR)).float().cpu().numpy().mean(axis=0))
    return np.stack(rows)


def comparison_table(models, preds, data, final):
    y_test = data["test"]["y"]
    rows = []
    for name in models:
        p = preds[name]
        test = E.scores(y_test, p["test"])
        lo, hi = E.accuracy_ci(y_test, p["test"])
        row = {"approach": name,
               "train acc": E.scores(data["train"]["y"], p["train"])["accuracy"],
               "valid acc": E.scores(data["valid"]["y"], p["valid"])["accuracy"],
               "test acc": test["accuracy"], "test acc 95% CI": f"{lo:.3f} to {hi:.3f}",
               "precision": test["precision"], "recall": test["recall"], "macro F1": test["f1"],
               "final minus this (95% CI)": "-"}
        if name != final:
            d, dlo, dhi = E.accuracy_diff_ci(y_test, preds[final]["test"], p["test"])
            row["final minus this (95% CI)"] = f"{d:+.3f} ({dlo:+.3f} to {dhi:+.3f})"
        rows.append(row)
    return pd.DataFrame(rows)


def block(table, index=False):
    return ["```", table.to_string(index=index, float_format=lambda v: f"{v:.3f}"), "```", ""]


def plot_comparison(models, preds, y_test, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (name, spec) in enumerate(models.items()):
        acc = E.scores(y_test, preds[name]["test"])["accuracy"]
        lo, hi = E.accuracy_ci(y_test, preds[name]["test"])
        kind = "dummy" if name == DUMMY else spec["input"]
        ax.barh(i, acc, height=0.7, color=COLOURS[kind])
        ax.errorbar(acc, i, xerr=[[acc - lo], [hi - acc]], color="#0b0b0b", capsize=3, lw=1)
    ax.set_yticks(range(len(models)), list(models))
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test accuracy (bars: 95% bootstrap interval)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e2", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=COLOURS[k], label=label) for k, label in
                       (("dummy", "dummy"), ("handcrafted", "handcrafted features"),
                        ("ast", "AST embeddings"))],
              loc="upper center", bbox_to_anchor=(0.4, 1.12), ncol=3, frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true, y_pred, genres, title, path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=range(len(genres)), display_labels=genres, cmap="Blues",
        xticks_rotation=45, colorbar=False, ax=ax)
    ax.set_title(title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_outside(models, preds, final, data):
    """final model and dummy on clips from outside GTZAN"""
    genres = data["test"]["genres"]
    clips = pd.read_csv(OUTSIDE / "manifest.csv")
    y = np.array([genres.index(g) for g in clips.genre])
    X = {"ast": embed_files([OUTSIDE / p for p in clips.path]),
         "handcrafted": np.zeros((len(clips), 1))}  # only the dummy reads this, and ignores it

    outside = {name: np.array([m.predict(X[models[name]["input"]]) for m in models[name]["runs"]])
               for name in (DUMMY, final)}
    rows = []
    for name, p in outside.items():
        s = E.scores(y, p)
        lo, hi = E.accuracy_ci(y, p)
        rows.append({"approach": name, "outside acc": s["accuracy"],
                     "outside acc 95% CI": f"{lo:.3f} to {hi:.3f}", "precision": s["precision"],
                     "recall": s["recall"], "macro F1": s["f1"]})
    final_pred = outside[final][0]

    by_genre = E.per_genre(y, final_pred, genres)
    test = E.per_genre(data["test"]["y"], preds[final]["test"][0], genres)
    by_genre["GTZAN test recall"] = test["recall"]

    plot_confusion(y, final_pred, genres, f"{final}, outside clips",
                   OUT / "confusion_outside.png")
    clips.assign(true=clips.genre, predicted=[genres[i] for i in final_pred])[
        ["path", "title", "artist", "true", "predicted"]].to_csv(
        OUT / "outside_predictions.csv", index=False)

    return [f"## Clips outside GTZAN ({len(clips)} FMA clips, reported separately)", "",
            *block(pd.DataFrame(rows)),
            f"### Per genre, {final}", "", *block(by_genre, index=True)]


def main():
    data = {split: load_split(split) for split in ("train", "valid", "test")}
    genres = data["test"]["genres"]
    models = build_models()
    preds = {name: fit_and_predict(spec, data) for name, spec in models.items()}
    final = E.best_on_validation(
        {name: {"valid": E.scores(data["valid"]["y"], p["valid"])["accuracy"]}
         for name, p in preds.items()})
    assert models[final]["input"] == "ast" and len(models[final]["runs"]) == 1

    OUT.mkdir(parents=True, exist_ok=True)
    y_test, final_test = data["test"]["y"], preds[final]["test"][0]
    plot_comparison(models, preds, y_test, OUT / "comparison.png")
    plot_confusion(y_test, final_test, genres, f"{final}, GTZAN test",
                   OUT / "confusion_test.png")
    wrong = E.mistakes(data["test"]["paths"], y_test, final_test, genres)
    pd.DataFrame(wrong).to_csv(OUT / "test_mistakes.csv", index=False)

    sizes = " / ".join(f"{split} {len(d['y'])}" for split, d in data.items())
    lines = ["# Evaluation, GTZAN fault-filtered split", "",
             f"{sizes} clips. Models fitted on train only.",
             f"Final model, highest validation accuracy: **{final}**.",
             "Test scores of the other models are for comparison only.",
             f"Intervals: {E.N_BOOT} bootstrap resamples of the clips. "
             "MLP rows average 3 seeds.", "",
             "## All approaches", "",
             *block(comparison_table(models, preds, data, final)),
             f"## Per genre on test, {final}", "",
             *block(E.per_genre(y_test, final_test, genres), index=True),
             f"{len(wrong)} wrong test clips are listed in `evaluation/test_mistakes.csv`.", "",
             *evaluate_outside(models, preds, final, data)]
    (ROOT / "outputs" / "evaluation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
