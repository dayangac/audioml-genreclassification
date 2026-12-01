from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy import signal

N_BOOT = 2000


def envelope(y, sr, hop=16):
    """amplitude envelope smoothed below 40 Hz, one value per hop samples"""
    sos = signal.butter(2, 40, fs=sr, output="sos")
    return signal.sosfiltfilt(sos, np.abs(np.asarray(y, dtype=np.float64)))[::hop]


def envelope_lag(ref, out, sr, max_ms=100, hop=16):
    """samples by which out lags ref (positive = out is late), from envelope cross-correlation"""
    a, b = envelope(ref, sr, hop), envelope(out, sr, hop)
    a, b = a - a.mean(), b - b.mean()
    if not a.any() or not b.any():
        return 0
    max_lag = int(max_ms * sr / 1000) // hop
    c = signal.correlate(b, a, mode="full")
    mid = len(a) - 1
    window = c[mid - max_lag:mid + max_lag + 1]
    return int((np.argmax(window) - max_lag) * hop)


def log_mel(y, sr):
    return librosa.feature.melspectrogram(y=np.asarray(y, dtype=np.float32), sr=sr, n_fft=1024,
                                          hop_length=256, n_mels=128)


def logmel_distance(clean, other, sr, floor_db=80):
    """mean absolute dB difference of 128-band log-mel spectrograms, floored relative to the clean peak"""
    a, b = log_mel(clean, sr), log_mel(other, sr)
    peak = max(a.max(), 1e-20)
    to_db = lambda s: np.maximum(10 * np.log10(np.maximum(s, 1e-20) / peak), -floor_db)  # noqa: E731
    return float(np.mean(np.abs(to_db(a) - to_db(b))))


def displacement(emb, clean):
    """per-clip distance moved, in units of the mean distance of clean clips from their centroid"""
    spread = np.linalg.norm(clean - clean.mean(axis=0), axis=1).mean()
    return np.linalg.norm(emb - clean, axis=1) / spread


def _resampled_means(per_clip, n_boot, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(per_clip), size=(n_boot, len(per_clip)))
    return per_clip[idx].mean(axis=1)


def rate_ci(flags, n_boot=N_BOOT, seed=0):
    """share of True flags with a 95% bootstrap interval over clips"""
    flags = np.asarray(flags, dtype=float)
    lo, hi = np.percentile(_resampled_means(flags, n_boot, seed), [2.5, 97.5]).tolist()
    return float(flags.mean()), lo, hi


def paired_diff_ci(a, b, n_boot=N_BOOT, seed=0):
    """rate of a minus rate of b with a 95% interval, both on the same resampled clips"""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    lo, hi = np.percentile(_resampled_means(diff, n_boot, seed), [2.5, 97.5]).tolist()
    return float(diff.mean()), lo, hi


def moves(clean, pred, genres):
    """counts of changed predictions, rows = clean prediction, columns = new prediction"""
    table = np.zeros((len(genres), len(genres)), dtype=int)
    changed = clean != pred
    np.add.at(table, (clean[changed], pred[changed]), 1)
    return pd.DataFrame(table, index=list(genres), columns=list(genres))


def move_shares(clean, pred, genres):
    """share of changed predictions that land on each genre"""
    counts = moves(clean, pred, genres).sum(axis=0)
    total = counts.sum()
    return counts / total if total else counts.astype(float)


def agreement(preds):
    """share of clips on which each pair of prediction sets agree"""
    names = list(preds)
    table = [[float(np.mean(preds[a] == preds[b])) for b in names] for a in names]
    return pd.DataFrame(table, index=names, columns=names)


def nearest(target, levels):
    return min(levels, key=lambda name: abs(levels[name] - target))


def label_indices(id2label, names):
    lookup = {label: int(i) for i, label in id2label.items()}
    return [lookup[name] for name in names]


def subset(n, limit):
    """all indices, or limit indices spread evenly over the split so every genre appears"""
    if limit is None or limit >= n:
        return list(range(n))
    return np.linspace(0, n - 1, limit).round().astype(int).tolist()


def cache_path(folder, name, limit):
    return Path(folder) / (f"{name}_limit{limit}.npz" if limit else f"{name}.npz")


def ensure_condition(name, clips, keys, folder, limit, embed, imap, process, batch=16):
    """embeddings, log-mel distance and lag per clip for one condition, cached to folder"""
    path = cache_path(folder, name, limit)
    if path.exists():
        cached = np.load(path, allow_pickle=False)
        if list(cached["keys"]) == list(keys):
            return {k: cached[k] for k in ("emb", "mel", "lag")}
    embs, mels, lags, audio = [], [], [], []

    def flush():
        if audio:
            embs.append(embed(audio))
            audio.clear()

    jobs = [(name, str(clip), key) for clip, key in zip(clips, keys)]
    for out, mel, lag in imap(process, jobs):
        audio.append(out)
        mels.append(mel)
        lags.append(lag)
        if len(audio) == batch:
            flush()
    flush()
    result = {"emb": np.concatenate(embs), "mel": np.array(mels), "lag": np.array(lags)}
    Path(folder).mkdir(parents=True, exist_ok=True)
    np.savez(path, keys=np.array(keys), **result)
    return result
