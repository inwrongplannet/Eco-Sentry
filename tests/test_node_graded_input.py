"""The node must give a graded model the input it was trained on, and must not vote away a lone gunshot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")

from ecosentry.arch1_audio import extract_mel_spectrogram
from ecosentry.arch4_training import SpikingNetwork, softmax
from ecosentry.arch5_inference import EcoSentryInference
from ecosentry.config import SNNConfig
from ecosentry.synth import synthesize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import final_runner as fr  # noqa: E402

GUNSHOT, CHAINSAW, AMBIENT = 0, 1, 3


@pytest.fixture(scope="module")
def clips():
    rng = np.random.default_rng(3)
    # 4 s clips, so the padded silent frames are covered too
    return [synthesize(c, "corbett", 4.0, 16_000, rng) for c in range(4)]


@pytest.fixture
def graded_model(clips):
    mels = [{"mel": extract_mel_spectrogram(a, fr.CFG.audio, 16_000, fr.DCFG.n_frames)} for a in clips]
    mean, sd = fr.band_stats(mels)
    model = SpikingNetwork(SNNConfig(seed=5))
    model.metadata = {"band_mean": mean.tolist(), "band_sd": sd.tolist()}
    return model, fr.encode_graded(mels, (mean, sd))


def test_node_matches_the_evaluation_code(tmp_path, clips, graded_model):
    model, expected = graded_model
    engine = EcoSentryInference.from_checkpoint(model.save(tmp_path / "model.npz"))
    assert engine.n_frames == fr.DCFG.n_frames
    probs = softmax(model.predict_logits(expected))
    for audio, x, p in zip(clips, expected, probs):
        mel = extract_mel_spectrogram(audio, engine.audio_cfg, 16_000, engine.n_frames)
        np.testing.assert_array_equal(engine._encode(mel), x)
        result = engine.process_audio(audio, 16_000, use_temporal_filter=False)
        np.testing.assert_allclose(list(result["probabilities"].values()), p, atol=1e-5)
        assert result["input_mode"] == "graded" and result["input_firing_rate"] is None


def test_graded_model_refuses_spikes(clips, graded_model):
    engine = EcoSentryInference(graded_model[0])
    spikes = np.zeros((1000, 64, 1), np.uint8)
    for call in (engine.process_spikes, engine.classify_spikes):
        with pytest.raises(ValueError, match="graded input"):
            call(spikes)
    with pytest.raises(ValueError, match="graded input"):
        engine.audio_to_spikes(clips[0])
    with pytest.raises(ValueError, match="spike_gain"):
        EcoSentryInference(graded_model[0], spike_gain=2.0)


@pytest.mark.parametrize("bad", [{"band_mean": [0.0] * 64}, {"band_mean": [0.0] * 64, "band_sd": [0.0] * 64},
                                 {"band_mean": [0.0] * 3, "band_sd": [1.0] * 3}])
def test_incomplete_band_statistics_are_rejected(bad):
    model = SpikingNetwork(SNNConfig())
    model.metadata = bad
    with pytest.raises(ValueError, match="band_mean"):
        EcoSentryInference(model)


def test_spike_models_still_get_spikes(clips):
    model = SpikingNetwork(SNNConfig())
    model.metadata = {"spike_gain": 2.0}
    engine = EcoSentryInference(model, n_frames=400)
    spikes = engine.audio_to_spikes(clips[0], 16_000)
    assert set(np.unique(spikes)) <= {0, 1}
    a = engine.process_audio(clips[0], 16_000, use_temporal_filter=False)
    b = engine.process_spikes(spikes, use_temporal_filter=False)
    assert a["probabilities"] == b["probabilities"] and a["input_mode"] == "spikes"


def test_command_line_uses_the_full_window(tmp_path, clips, graded_model, capsys):
    from scipy.io import wavfile

    from ecosentry.cli import main

    model, expected = graded_model
    wavfile.write(tmp_path / "clip.wav", 16_000, clips[0].astype(np.float32))
    path = model.save(tmp_path / "model.npz")
    assert main(["infer", "--audio", str(tmp_path / "clip.wav"), "--model", str(path)]) == 0
    got = json.loads(capsys.readouterr().out)["probabilities"]
    np.testing.assert_allclose(list(got.values()), softmax(model.predict_logits(expected[:1]))[0], atol=1e-4)


def _alerts(classes, confidence=0.99):
    engine = EcoSentryInference(SpikingNetwork(SNNConfig()))
    out = []
    for i, c in enumerate(classes):
        result = dict(class_id=c, confidence=confidence, probabilities=np.full(4, 0.25), entropy=0.0)
        r = engine._decide(result, 10.0 * i, True, 0.0, {}, 0.0)
        out.append(r["class_name"] if r["alert"] else None)
    return out


def test_one_confident_gunshot_alerts_after_quiet_windows():
    assert _alerts([AMBIENT] * 4 + [GUNSHOT, AMBIENT]) == [None] * 4 + ["gunshot", None]
    assert _alerts([CHAINSAW] * 5 + [GUNSHOT])[-1] == "gunshot"


def test_a_gunshot_below_its_threshold_does_not_alert():
    assert _alerts([AMBIENT] * 4 + [GUNSHOT], confidence=0.90) == [None] * 5


def test_chainsaw_still_needs_the_vote():
    assert _alerts([AMBIENT] * 4 + [CHAINSAW, AMBIENT]) == [None] * 6
    assert _alerts([AMBIENT] * 4 + [CHAINSAW] * 3) == [None] * 6 + ["chainsaw"]
