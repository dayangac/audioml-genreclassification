import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extension"))
import artefacts as A  # noqa: E402
import transforms as T  # noqa: E402

SR = 16000


def music(seconds=3.0, seed=0):
    # decaying noise bursts every 0.25 s plus a tone, so envelopes have clear onsets
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    bursts = np.exp(-30 * (t % 0.25)) * rng.normal(size=t.size)
    return (0.3 * bursts + 0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_lag_of_an_identical_signal_is_zero():
    y = music()
    assert A.envelope_lag(y, y, SR) == 0


@pytest.mark.parametrize("shift", [160, -320])
def test_lag_finds_a_known_delay_and_its_sign(shift):
    y = music()
    delayed = np.roll(y, shift)
    assert abs(A.envelope_lag(y, delayed, SR) - shift) <= 16


def test_logmel_distance_is_zero_for_identical_and_grows_with_noise():
    y = music()
    quiet = T.add_noise(y, 40, seed=1)
    loud = T.add_noise(y, 10, seed=1)
    assert A.logmel_distance(y, y, SR) == pytest.approx(0.0)
    assert 0 < A.logmel_distance(y, quiet, SR) < A.logmel_distance(y, loud, SR)


def test_logmel_distance_of_a_gain_change_is_the_gain_in_db():
    y = music()
    assert A.logmel_distance(y, 0.5 * y, SR) == pytest.approx(20 * np.log10(2), abs=0.05)


def test_displacement_is_scaled_by_the_spread_of_clean_clips():
    clean = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    moved = clean + np.array([0.5, 0.0])
    assert np.allclose(A.displacement(clean, clean), 0.0)
    assert np.allclose(A.displacement(moved, clean), 0.5)


def test_changed_rate_and_interval():
    clean = np.zeros(100, dtype=int)
    pred = np.array([1] * 30 + [0] * 70)
    rate, lo, hi = A.rate_ci(pred != clean)
    assert rate == pytest.approx(0.3)
    assert 0.2 < lo < 0.3 < hi < 0.4
    assert A.rate_ci(pred != clean) == (rate, lo, hi)


def test_interval_of_no_changes_is_zero():
    assert A.rate_ci(np.zeros(10, dtype=bool)) == (0.0, 0.0, 0.0)


def test_paired_difference_uses_the_same_clips():
    a = np.array([True] * 10 + [False] * 40)
    b = np.array([True] * 9 + [False] * 41)
    diff, lo, hi = A.paired_diff_ci(a, b)
    # a changes every clip b changes, so the difference can never be negative
    assert diff == pytest.approx(0.02)
    assert lo >= 0.0 and hi > 0.0


def test_moves_count_only_changed_predictions():
    genres = ["a", "b", "c"]
    clean = np.array([0, 0, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 0])
    table = A.moves(clean, pred, genres)
    assert table.loc["a", "b"] == 1 and table.loc["c", "b"] == 1 and table.loc["c", "a"] == 1
    assert table.to_numpy().sum() == 3
    assert np.trace(table.to_numpy()) == 0


def test_move_shares_sum_to_one_over_target_genres():
    genres = ["a", "b", "c"]
    shares = A.move_shares(np.array([0, 0, 1, 2]), np.array([1, 1, 1, 0]), genres)
    assert shares.sum() == pytest.approx(1.0)
    assert shares["b"] == pytest.approx(2 / 3) and shares["c"] == 0.0


def test_move_shares_with_no_changes_are_zero():
    shares = A.move_shares(np.array([0, 1]), np.array([0, 1]), ["a", "b"])
    assert (shares == 0).all()


def test_agreement_is_symmetric_with_ones_on_the_diagonal():
    preds = {"x": np.array([0, 1, 2, 3]), "y": np.array([0, 1, 0, 0]), "z": np.array([0, 1, 2, 0])}
    table = A.agreement(preds)
    assert isinstance(table, pd.DataFrame)
    assert np.allclose(np.diag(table), 1.0)
    assert table.loc["x", "y"] == table.loc["y", "x"] == pytest.approx(0.5)
    assert table.loc["x", "z"] == pytest.approx(0.75)


def test_nearest_level_picks_closest_distance():
    assert A.nearest(2.2, {"noise_40": 0.5, "noise_30": 1.8, "noise_20": 4.0}) == "noise_30"


def test_genre_indices_follow_the_given_order():
    id2label = {0: "Speech", 1: "Rock music", 2: "Blues", 3: "Jazz"}
    assert A.label_indices(id2label, ["Blues", "Rock music"]) == [2, 1]
    with pytest.raises(KeyError):
        A.label_indices(id2label, ["Polka"])


def test_subset_spreads_over_the_split_and_keeps_order():
    assert A.subset(10, None) == list(range(10))
    idx = A.subset(100, 5)
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 5 and idx == sorted(idx)
    assert A.subset(3, 5) == [0, 1, 2]


def test_cache_path_depends_on_the_limit(tmp_path):
    assert A.cache_path(tmp_path, "clean", None).name == "clean.npz"
    assert A.cache_path(tmp_path, "clean", 24).name == "clean_limit24.npz"


def test_noise_has_the_requested_snr_and_repeats_with_the_seed():
    y = music()
    out = T.add_noise(y, 20, seed=3)
    snr = 10 * np.log10(np.mean(y ** 2) / np.mean((out - y) ** 2))
    assert snr == pytest.approx(20, abs=0.01)
    assert np.array_equal(out, T.add_noise(y, 20, seed=3))
    assert not np.array_equal(out, T.add_noise(y, 20, seed=4))


def test_random_eq_is_gentle_and_seeded():
    y = music()
    out = T.random_eq(y, SR, seed=5)
    assert np.array_equal(out, T.random_eq(y, SR, seed=5))
    assert 0 < A.logmel_distance(y, out, SR) < 3.0
    assert A.envelope_lag(y, out, SR) == 0


def test_crop_takes_ten_seconds_after_the_margin():
    seg = np.arange(12 * SR, dtype=np.float32)
    out = T.crop(seg, SR)
    assert len(out) == 10 * SR and out[0] == SR


def test_crop_pads_short_input():
    out = T.crop(np.ones(5 * SR, dtype=np.float32), SR)
    assert len(out) == 10 * SR and out[-1] == 0


def test_every_condition_has_a_transform():
    for name in T.CONDITIONS:
        assert callable(T.transform(name))
    with pytest.raises(KeyError):
        T.transform("nope")


@pytest.mark.parametrize("name", ["clean", "stft_istft", "pv_roundtrip", "resample_roundtrip",
                                  "librosa_rt_1", "rb2_rt_1", "rb3_rt_1", "torchaudio_rt_1",
                                  "librosa_up1", "rb3_up1", "mp3_64k", "gain_-6"])
def test_transforms_keep_length_and_timing(name):
    y = music(4.0)
    out = T.transform(name)(y, "clip.wav")
    assert out.shape == y.shape and out.dtype == np.float32
    assert abs(A.envelope_lag(y, out, SR)) <= 10 * SR // 1000


def test_null_transforms_leave_the_signal_nearly_unchanged():
    y = music(4.0)
    assert np.allclose(T.transform("clean")(y, "a"), y)
    assert A.logmel_distance(y, T.transform("stft_istft")(y, "a"), SR) < 0.01


def test_speed_change_keeps_length():
    y = music(4.0)
    out = T.transform("speed_up1")(y, "a")
    assert out.shape == y.shape and out.dtype == np.float32


@pytest.mark.parametrize("name", ["noise_40", "noise_10", "random_eq"])
def test_seeded_conditions_depend_on_the_clip(name):
    y = music(2.0)
    first = T.transform(name)(y, "blues/a.wav")
    assert first.shape == y.shape
    assert np.array_equal(first, T.transform(name)(y, "blues/a.wav"))
    assert not np.array_equal(first, T.transform(name)(y, "blues/b.wav"))


def fake_process(job):
    name, clip, key = job
    return np.full(4, float(clip), dtype=np.float32), 1.0, 0


def test_ensure_condition_caches_and_recomputes_for_new_clips(tmp_path):
    calls = []

    def embed(batch):
        calls.append(len(batch))
        return np.array(batch)[:, :2]

    first = A.ensure_condition("c", ["1", "2", "3"], ["a", "b", "c"], tmp_path, None, embed, map, fake_process, batch=2)
    assert first["emb"].shape == (3, 2) and calls == [2, 1]
    assert np.allclose(first["emb"][:, 0], [1, 2, 3])
    again = A.ensure_condition("c", ["1", "2", "3"], ["a", "b", "c"], tmp_path, None, embed, map, fake_process)
    assert calls == [2, 1] and np.array_equal(again["emb"], first["emb"])
    other = A.ensure_condition("c", ["5"], ["e"], tmp_path, None, embed, map, fake_process)
    assert other["emb"][0, 0] == 5
