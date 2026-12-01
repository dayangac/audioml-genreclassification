import subprocess
import tempfile
import warnings
import zlib
from functools import partial
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

import artefacts

SR = 16000
START_S, WIN_S, MARGIN_S = 10, 10, 1
R = 2 ** (1 / 12)


def load_segment(path):
    """the 10 s window starting at 10 s, with a 1 s margin each side so edge effects fall outside it"""
    y, _ = librosa.load(path, sr=SR, mono=True, offset=START_S - MARGIN_S,
                        duration=WIN_S + 2 * MARGIN_S)
    return librosa.util.fix_length(y, size=(WIN_S + 2 * MARGIN_S) * SR).astype(np.float32)


def crop(seg, sr=SR):
    return librosa.util.fix_length(seg[MARGIN_S * sr:], size=WIN_S * sr).astype(np.float32)


def _same_length(out, n):
    return librosa.util.fix_length(np.asarray(out, dtype=np.float32), size=n)


def _centre(out, n):
    """pad or trim both ends equally so the middle stays in place"""
    out = np.asarray(out, dtype=np.float32)
    if len(out) >= n:
        start = (len(out) - n) // 2
        return out[start:start + n]
    left = (n - len(out)) // 2
    return np.pad(out, (left, n - len(out) - left))


def add_noise(y, snr_db, seed):
    noise = np.random.default_rng(seed).normal(size=len(y))
    noise *= np.sqrt(np.mean(y ** 2) / np.mean(noise ** 2) / 10 ** (snr_db / 10))
    return (y + noise).astype(np.float32)


def gain(y, db):
    return (y * 10 ** (db / 20)).astype(np.float32)


def _peaking(f0, db, q, sr):
    a = 10 ** (db / 40)
    w = 2 * np.pi * f0 / sr
    alpha = np.sin(w) / (2 * q)
    b = [1 + alpha * a, -2 * np.cos(w), 1 - alpha * a]
    den = [1 + alpha / a, -2 * np.cos(w), 1 - alpha / a]
    return np.concatenate([b, den]) / den[0]


def random_eq(y, sr, seed, bands=3, max_db=3.0):
    """three peaking filters, random centre 100 Hz to 6 kHz and gain within +-3 dB, zero phase"""
    rng = np.random.default_rng(seed)
    sos = np.stack([_peaking(f, g, 1.0, sr) for f, g in
                    zip(np.exp(rng.uniform(np.log(100), np.log(6000), bands)),
                        rng.uniform(-max_db, max_db, bands))])
    return signal.sosfiltfilt(sos, y).astype(np.float32)


def stft_istft(y):
    return _same_length(librosa.istft(librosa.stft(y), length=len(y)), len(y))


def pv_roundtrip(y):
    out = librosa.effects.time_stretch(librosa.effects.time_stretch(y, rate=R), rate=1 / R)
    return _same_length(out, len(y))


def resample_roundtrip(y):
    up = librosa.resample(y, orig_sr=SR, target_sr=SR * R)
    return _same_length(librosa.resample(up, orig_sr=SR * R, target_sr=SR), len(y))


def librosa_shift(y, steps):
    return _same_length(librosa.effects.pitch_shift(y, sr=SR, n_steps=steps), len(y))


def rubberband(y, steps, engine):
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(src, y, SR, subtype="FLOAT")
        tool = "rubberband" if engine == 2 else "rubberband-r3"
        cmd = [tool, "-q", "-p", str(steps), str(src), str(dst)]
        subprocess.run(cmd, check=True, capture_output=True)
        out, _ = sf.read(dst, dtype="float32")
    return _same_length(out, len(y))


def torchaudio_shift(y, steps):
    import torch
    import torchaudio
    out = torchaudio.functional.pitch_shift(torch.from_numpy(np.ascontiguousarray(y))[None], SR, steps)
    return _same_length(out[0].numpy(), len(y))


def speed_up(y):
    # read the samples as if recorded at SR*R: pitch and tempo both rise
    return _centre(librosa.resample(y, orig_sr=SR * R, target_sr=SR), len(y))


def mp3(y, bitrate="64k"):
    with tempfile.TemporaryDirectory() as tmp:
        src, enc, dst = (Path(tmp) / n for n in ("in.wav", "enc.mp3", "out.wav"))
        sf.write(src, y, SR, subtype="FLOAT")
        run = partial(subprocess.run, check=True, capture_output=True)
        run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c:a", "libmp3lame", "-b:a", bitrate, str(enc)])
        run(["ffmpeg", "-v", "error", "-y", "-i", str(enc), "-c:a", "pcm_f32le", "-ar", str(SR), str(dst)])
        out, _ = sf.read(dst, dtype="float32")
    return _same_length(out, len(y))


def _roundtrip(shift, k):
    return lambda y: shift(shift(y, k), -k)


def _seeded(fn):
    return lambda y, key: fn(y, seed=zlib.crc32(key.encode()))


def _plain(fn):
    return lambda y, key: fn(y)


KS = (0.5, 1, 2, 4)
CONDITIONS = {
    "clean": _plain(lambda y: y.copy()),
    "stft_istft": _plain(stft_istft),
    "pv_roundtrip": _plain(pv_roundtrip),
    "resample_roundtrip": _plain(resample_roundtrip),
    **{f"librosa_rt_{k:g}": _plain(_roundtrip(librosa_shift, k)) for k in KS},
    "rb2_rt_1": _plain(_roundtrip(partial(rubberband, engine=2), 1)),
    **{f"rb3_rt_{k:g}": _plain(_roundtrip(partial(rubberband, engine=3), k)) for k in KS},
    "torchaudio_rt_1": _plain(_roundtrip(torchaudio_shift, 1)),
    "librosa_up1": _plain(partial(librosa_shift, steps=1)),
    "rb2_up1": _plain(partial(rubberband, steps=1, engine=2)),
    "rb3_up1": _plain(partial(rubberband, steps=1, engine=3)),
    "speed_up1": _plain(speed_up),
    **{f"noise_{snr}": _seeded(partial(add_noise, snr_db=snr)) for snr in (40, 30, 20, 10)},
    "gain_-6": _plain(partial(gain, db=-6)),
    "random_eq": _seeded(lambda y, seed: random_eq(y, SR, seed)),
    "mp3_64k": _plain(mp3),
}


def transform(name):
    return CONDITIONS[name]


def quiet_worker():
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)


def process(job):
    """worker: apply one condition to one clip; returns the 10 s output, log-mel distance and lag"""
    name, path, key = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        seg = load_segment(path)
        clean, out = crop(seg), crop(transform(name)(seg, key))
        return out, artefacts.logmel_distance(clean, out, SR), artefacts.envelope_lag(clean, out, SR)
