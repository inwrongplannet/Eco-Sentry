import json, sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_final_runner import cli, fr, rep, world  # noqa: F401
import screen_improvements as sc


def test_plan_covers_every_job_once(monkeypatch):
    old = fr.planned_jobs()
    monkeypatch.setattr(fr, "PLAN", "graded")
    jobs = fr.planned_jobs()
    assert len(jobs) == len(set(jobs)) == 106 and len(old) == 117 and not set(jobs) & set(old)
    parts = [fr.shard_jobs(f"{i}/4") for i in range(1, 5)]
    assert sorted(sum(parts, [])) == sorted(jobs)


def test_graded_input_uses_training_scale_and_keeps_silence_zero(monkeypatch):
    r = np.random.default_rng(0)
    clips = [dict(mel=r.uniform(-70, -5, (fr.DCFG.n_frames, 64)).astype(np.float32)) for _ in range(3)]
    clips[0]["mel"][500:] = -80
    x = fr.encode_graded(clips, fr.band_stats(clips))[..., 0]
    assert (x[0, 500:] == 0).all()
    on = np.concatenate([x[0, :500], x[1], x[2]])
    np.testing.assert_allclose(on.mean(0), 0, atol=1e-3)
    np.testing.assert_allclose(on.std(0), 1, atol=1e-3)


def test_graded_plan_end_to_end(world, tmp_path, monkeypatch):  # noqa: F811
    first, work = tmp_path / "final", tmp_path / "final_graded"
    cli(world, first, "clips")
    small = {e: dict(s, synth=20, runs=1) for e, s in fr.EXPS.items()}
    monkeypatch.setattr(fr, "EXPS", small)
    monkeypatch.setattr(rep, "EXPS", small)
    monkeypatch.setattr(fr, "DCFG", replace(fr.DCFG, n_frames=100))
    (first / "cache").mkdir()
    fr._synth_cache(str(first), 42, 20)
    rows = fr.read_clips(first, "all")
    roots = {"ESC-50": "esc", "UrbanSound8K": "us", "FSC22": "fsc"}
    fr._save_mels((fr._mel_file(world / roots[r["dataset"]] / r["file"]) for r in rows), len(rows), first / "cache/real")
    real_synth = fr.Store.synth
    monkeypatch.setattr(fr.Store, "synth", lambda s, seed, n: real_synth(s, seed, 20))
    work.mkdir()
    for d in ("clips", "cache"):
        (work / d).symlink_to(first / d)
    for e in ("exp4", "exp5"):
        fr.run_job(first, f"{e}/v6_class_weighted/run_1", epochs=1)
    import final_report_graded as g
    monkeypatch.setattr(fr, "PLAN", "graded")
    for j in fr.planned_jobs():
        fr.run_job(work, j, epochs=1)
        assert fr.complete(work, j), j
    sc.run(first, "graded/run_1", epochs=1)  # the design trained here is the one that was screened
    old = np.load(first / "screen/graded/run_1/model.npz")
    new = np.load(work / "runs/exp5/final/run_1/model.npz")
    for k in ("W1", "W2", "W3", "b1", "b2", "b3"):
        np.testing.assert_array_equal(old[k], new[k])
    monkeypatch.setattr(sys, "argv", ["x", "--work", str(work), "--out", str(work / "results")])
    assert g.main() == 0
    m = json.loads((work / "results/metrics.json").read_text())
    assert all(m[f"{e}/{v}"] for e in small for v in fr.GRADED if e != "exp2" or v in ("final", "unweighted", "spike_input"))
    assert "Incomplete" not in (work / "results/09_final_summary.md").read_text()
