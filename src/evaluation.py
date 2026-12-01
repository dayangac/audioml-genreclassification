import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

N_BOOT = 10_000


def scores(y_true, preds):
    """accuracy and macro precision, recall, F1, averaged over runs (runs x clips)"""
    rows = [(accuracy_score(y_true, p),
             *precision_recall_fscore_support(y_true, p, average="macro", zero_division=0)[:3])
            for p in preds]
    return dict(zip(("accuracy", "precision", "recall", "f1"), np.mean(rows, axis=0).tolist()))


def _resampled_means(per_clip, seed):
    """mean of per_clip over bootstrap resamples of the clips"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(per_clip), size=(N_BOOT, len(per_clip)))
    return per_clip[idx].mean(axis=1)


def accuracy_ci(y_true, preds, seed=0):
    """95% bootstrap interval of the accuracy"""
    correct = (np.asarray(preds) == y_true).mean(axis=0)
    return tuple(np.percentile(_resampled_means(correct, seed), [2.5, 97.5]).tolist())


def accuracy_diff_ci(y_true, preds_a, preds_b, seed=0):
    """accuracy of a minus b with a 95% interval, both scored on the same resampled clips"""
    diff = (np.asarray(preds_a) == y_true).mean(axis=0) - (np.asarray(preds_b) == y_true).mean(axis=0)
    lo, hi = np.percentile(_resampled_means(diff, seed), [2.5, 97.5]).tolist()
    return float(diff.mean()), lo, hi


def per_genre(y_true, y_pred, genres):
    p, r, f1, n = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(genres)), zero_division=0)
    return pd.DataFrame({"clips": n, "precision": p, "recall": r, "f1": f1}, index=genres)


def mistakes(paths, y_true, y_pred, genres):
    return [{"path": path, "true": genres[t], "predicted": genres[p]}
            for path, t, p in zip(paths, y_true, y_pred) if t != p]


def best_on_validation(results):
    return max(results, key=lambda name: results[name]["valid"])
