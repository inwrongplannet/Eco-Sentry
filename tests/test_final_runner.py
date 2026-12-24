import csv, json, os, subprocess, sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import final_report as rep
import final_runner as fr
from scipy.io import wavfile
from ecosentry.arch4_training import SpikingNetwork, calibrate_initialization, train_snn
from ecosentry.config import SNNConfig
from ecosentry import fast_snn
from ecosentry.fast_snn import FastSpikingNetwork

FSC_NAMES = ["Gunshot", "Chainsaw", "VehicleEngine", "Helicopter", "Fire", "Rain", "Wind", "Thunderstorm", "WaterDrops",
             "BirdChirping", "Insect", "Frog", "Axe", "Handsaw", "WoodChop", "Generator", "Firework", "Silence"]


def toy(n=24, t=60, seed=0):
    r = np.random.default_rng(seed)
    y = np.arange(n) % 4
    x = (r.random((n, t, 64)) < 0.15).astype(np.float32)
    for i, c in enumerate(y):
        x[i, :, c * 16:c * 16 + 16] = r.random((t, 16)) < 0.5
    x[: n // 4] *= 0.7  # fractional values, as mixup produces
    return x, y


def test_fast_kernel_matches_reference():
    x, y = toy()
    ref = SpikingNetwork(SNNConfig())
    calibrate_initialization(ref, x)
    fast = FastSpikingNetwork(SNNConfig())
    fast.params = {k: v.copy() for k, v in ref.params.items()}
    out = ref.forward(x, record=True)
    loss, grads = ref.backward(out["cache"], out["logits"], y)
    loss2, grads2, logits2 = fast.loss_and_grads(x, y)
    assert loss2 == pytest.approx(loss, rel=1e-5)
    np.testing.assert_allclose(logits2, out["logits"], atol=1e-5)
    np.testing.assert_allclose(fast.forward(x)["logits"], out["logits"], atol=1e-5)
    for k in grads:
        assert np.linalg.norm(grads[k] - grads2[k]) <= 1e-3 * np.linalg.norm(grads[k]) + 1e-9, k


def test_flushing_denormals_is_scoped_and_changes_no_result(monkeypatch):
    tiny = np.full(4, 1e-39, np.float32)
    x, y = toy()
    m = FastSpikingNetwork(SNNConfig())
    calibrate_initialization(m, x)
    m.params["W3"][:, 0] = 0  # with near-zero readout gradients
    a = m.loss_and_grads(x, y)
    assert (tiny * np.float32(1.0) != 0).all()  # normal behaviour restored afterwards
    monkeypatch.setattr(fast_snn, "_LIBM", None)
    b = m.loss_and_grads(x, y)
    assert a[0] == b[0]
    for k in a[1]:
        np.testing.assert_array_equal(a[1][k], b[1][k])


def test_class_weights_scale_loss():
    x, y = toy()
    m = FastSpikingNetwork(SNNConfig(weight_decay=0.0))
    base, g, _ = m.loss_and_grads(x, y)
    dbl, g2, _ = m.loss_and_grads(x, y, np.full(4, 2.0))
    assert dbl == pytest.approx(2 * base)
    np.testing.assert_allclose(g2["W3"], 2 * g["W3"], rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("weights", [None, np.array([2.0, 1.0, 0.5, 0.5])])
def test_resume_matches_uninterrupted(tmp_path, weights):
    x, y = toy(32)
    run = lambda n, ck: train_snn(x, y, x[:8], y[:8], SNNConfig(epochs=n), model=FastSpikingNetwork(SNNConfig(epochs=n)),
                                  verbose=False, checkpoint_path=ck, class_weights=weights)
    full, h = run(6, tmp_path / "a.npz")
    run(3, tmp_path / "b.npz")
    resumed, h2 = run(6, tmp_path / "b.npz")
    assert h.val_losses == h2.val_losses
    for k in full.params:
        np.testing.assert_array_equal(full.params[k], resumed.params[k])


def test_threshold_rule():
    y = np.array([2] * 100 + [0] * 5)
    p = np.zeros((105, 4))
    p[:, 0] = np.r_[np.linspace(0.5, 0.99, 100), np.full(5, 0.97)]
    p[:, 3] = 1 - p[:, 0] - 1e-6
    for rate in (0.01, 0.05):
        thr = rep.threshold(y, p, 0, rate)
        assert rep.alerts(y, p, 0, thr)[3] == int(rate * 100)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Tiny fake copies of the three datasets, with recordings shared across them."""
    root = tmp_path_factory.mktemp("w")
    r = np.random.default_rng(0)

    def wav(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(p, 16000, (r.normal(size=8000) * 6000).astype(np.int16))

    def table(p, rows):
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
    esc, us, fsc = [], [], []
    for f in range(1, 6):
        for i, c in enumerate(("chainsaw", "engine", "rain")):
            esc.append(dict(filename=f"{f}-{i}.wav", fold=f, category=c, src_file=str(90000 + 10 * f + i)))
            wav(root / "esc/audio" / esc[-1]["filename"])
    for f in range(1, 11):
        for i, c in enumerate(("gun_shot", "siren", "street_music")):
            fid = 90000 + 10 * (f % 5 + 1) + 1 if c == "siren" else 80000 + 10 * f + i  # sirens share IDs with ESC-50
            us.append({"slice_file_name": f"{fid}-{f}.wav", "fsID": fid, "fold": f, "class": c})
            wav(root / f"us/fold{f}" / us[-1]["slice_file_name"])
    for c in FSC_NAMES:
        for i in range(6):
            src = f"{70000 + len(fsc)}__user{i % 5}__x.wav" if i < 5 else f"{c} {i}.wav.wav"
            fsc.append({"Source File Name": src, "Dataset File Name": f"{c}_{i}.wav", "Class ID": 1, "Class Name": c})
            wav(root / "fsc/Audios" / fsc[-1]["Dataset File Name"])
    table(root / "esc/meta/esc50.csv", esc)
    table(root / "us/UrbanSound8K.csv", us)
    table(root / "fsc/Metadata/m.csv", fsc)
    return root


def cli(world, work, *args, env=None):
    return subprocess.run([sys.executable, str(REPO / "scripts/final_runner.py"), *args, "--work", str(work), "--esc50", str(world / "esc"),
                           "--us8k", str(world / "us"), "--fsc22", str(world / "fsc")], check=True, env={**os.environ, **(env or {})})


def test_clip_lists_do_not_depend_on_hash_seed(world, tmp_path):
    for h in ("1", "2"):
        cli(world, tmp_path / h, "clips", env={"PYTHONHASHSEED": h})
    a, b = ((tmp_path / h / "clips/checksums.json").read_text() for h in ("1", "2"))
    assert a == b


def test_no_recording_or_uploader_crosses_partitions(world, tmp_path):
    cli(world, tmp_path, "clips")
    dropped = 0
    for e, s in fr.EXPS.items():
        rows = fr.read_clips(tmp_path, e)
        assert not {r["category"] for r in rows} & {"Axe", "Handsaw", "WoodChop", "Generator", "Firework", "Silence"}
        for k in range(1, s["runs"] + 1):
            part, info = fr.split_real(rows, e, k)
            assert info["dropped"]["test"] == 0
            dropped += info["dropped"]["train"]
            for key in ("freesound_id", "group"):
                ids = [{r[key] for r in part[p]} - {""} for p in ("train", "val", "test")]
                assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert dropped > 0
    path = tmp_path / "clips/exp4.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(RuntimeError, match="changed"):
        fr.read_clips(tmp_path, "exp4")


def test_shards_cover_every_job_once():
    parts = [fr.shard_jobs(f"{i}/4") for i in range(1, 5)]
    assert sorted(sum(parts, [])) == sorted(fr.planned_jobs()) == sorted(fr.shard_jobs("1/1"))


@pytest.mark.parametrize("name,want", [
    ("17548__A.wav", ("17548", "id:17548")), ("17548_B.wav", ("17548", "id:17548")), ("34065.wav", ("34065", "id:34065")),
    ("174287__ingudios__rec-1.wav", ("174287", "user:ingudios")), ("128469_(1)_be-steele__igor.wav", ("128469", "user:be-steele")),
    ("164274_(1)_Carpentry - sawing.aif.wav", ("164274", "id:164274")), ("20181207.electric.wav", ("20181207", "id:20181207")),
    ("chainsaw 5.wav.wav", ("", "series:chainsaw")), ("Chainsaw 1.wav.wav", ("", "series:chainsaw"))])
def test_fsc22_source_names(name, want):
    assert fr.fsc_source(name) == want


def test_unknown_fsc22_names_stop_the_run(world, tmp_path):
    (tmp_path / "Metadata").mkdir()
    text = (world / "fsc/Metadata/m.csv").read_text().replace("Helicopter", "Rotorcraft")
    (tmp_path / "Metadata/m.csv").write_text(text)
    with pytest.raises(SystemExit, match="helicopter"):
        fr.fsc_rows(tmp_path)


def test_every_variant_end_to_end(world, tmp_path, monkeypatch):
    cli(world, tmp_path, "clips")
    small = {e: dict(s, synth=20, runs=1) for e, s in fr.EXPS.items()}
    monkeypatch.setattr(fr, "EXPS", small)
    monkeypatch.setattr(rep, "EXPS", small)
    monkeypatch.setattr(fr, "DCFG", replace(fr.DCFG, n_frames=100))  # 1 s clips keep this quick
    (tmp_path / "cache").mkdir()
    fr._synth_cache(str(tmp_path), 42, 20)
    rows = fr.read_clips(tmp_path, "all")
    roots = {"ESC-50": "esc", "UrbanSound8K": "us", "FSC22": "fsc"}
    fr._save_mels((fr._mel_file(world / roots[r["dataset"]] / r["file"]) for r in rows), len(rows), tmp_path / "cache/real")
    real_synth = fr.Store.synth
    monkeypatch.setattr(fr.Store, "synth", lambda s, seed, n: real_synth(s, seed, 20))
    for j in fr.planned_jobs():
        fr.run_job(tmp_path, j, epochs=1)
        assert fr.complete(tmp_path, j), j
    monkeypatch.setattr(sys, "argv", ["x", "--work", str(tmp_path), "--out", str(tmp_path / "out")])
    assert rep.main() == 0  # same real test clips in every variant
    m = json.loads((tmp_path / "out/metrics.json").read_text())
    test = fr.split_real(fr.read_clips(tmp_path, "exp5"), "exp5", 1)[0]["test"]
    assert all(m[f"exp5/{v}"][0]["test"]["n"] == len(test) for v in fr.VARIANTS)
    assert "Incomplete" not in (tmp_path / "out/09_final_summary.md").read_text()
