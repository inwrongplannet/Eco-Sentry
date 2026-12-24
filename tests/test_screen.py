import csv, json, sys
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numba")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_final_runner import cli, fr, world  # noqa: F401  (world is a fixture)
import screen_improvements as sc


def test_every_idea_end_to_end_without_test_clips(world, tmp_path, monkeypatch, capsys):  # noqa: F811
    cli(world, tmp_path, "clips")
    monkeypatch.setattr(fr, "EXPS", {e: dict(s, synth=20, runs=1) for e, s in fr.EXPS.items()})
    monkeypatch.setattr(fr, "DCFG", replace(fr.DCFG, n_frames=100))
    (tmp_path / "cache").mkdir()
    fr._synth_cache(str(tmp_path), 42, 20)
    rows = fr.read_clips(tmp_path, "all")
    roots = {"ESC-50": "esc", "UrbanSound8K": "us", "FSC22": "fsc"}
    fr._save_mels((fr._mel_file(world / roots[r["dataset"]] / r["file"]) for r in rows), len(rows), tmp_path / "cache/real")
    fr.run_job(tmp_path, "exp5/v6_class_weighted/run_1", epochs=1)

    part = fr.split_real(fr.read_clips(tmp_path, "exp5"), "exp5", 1)[0]
    test = {(r["dataset"], r["file"]) for r in part["test"]}
    seen, attach = set(), fr.Store.attach
    monkeypatch.setattr(fr.Store, "attach", lambda s, rs: (seen.update((r["dataset"], r["file"]) for r in rs), attach(s, rs))[1])
    for idea in sc.IDEAS:
        sc.run(tmp_path, f"{idea}/run_1", epochs=1)
        with open(tmp_path / f"screen/{idea}/run_1/val.csv") as f:
            got = {(r["dataset"], r["file"]) for r in csv.DictReader(f) if r["dataset"] != "synthetic"}
        assert got == {(r["dataset"], r["file"]) for r in part["val"]}
    assert seen and not seen & test  # test clips were never even loaded

    fr.run_job(tmp_path, "exp5/final/run_1", epochs=1)
    seen.clear()
    extra_train, extra_val = sc.split_extra(fr.read_clips(tmp_path, "extra"), part, 1)
    n_saw = sum(r["label"] == 1 for r in part["train"])
    for idea, opt in sc.FIXES.items():
        sc.run(tmp_path, f"{idea}/run_1", epochs=1)
        n = json.loads((tmp_path / f"screen/{idea}/run_1/result.json").read_text())["train_clips"]
        if "saw" in opt:
            assert n["synthetic"][1] <= opt["saw"] * n_saw
        assert sum(n["FSC22"]) == sum(r["dataset"] == "FSC22" for r in part["train"]) + len(extra_train) * opt.get("lookalike", False)
    assert seen and not seen & test
    sc.report_fixes(tmp_path, tmp_path, [1])
    assert "few_saw_lookalike (1 runs)" in capsys.readouterr().out
    sc.report(tmp_path, [1])  # also asserts the validation clips equal the baseline's
    assert "all_three | 1" in capsys.readouterr().out


def test_saw_limit_and_lookalike_split_share_no_recordings():
    syn = [dict(label=i % 4, i=i) for i in range(40)]
    real = [dict(label=1)] * 3
    for ratio, want in ((0.0, 0), (1.0, 3), (99.0, 10)):
        got = sc.limit_saws(syn, real, ratio)
        assert sum(c["label"] == 1 for c in got) == want and sum(c["label"] != 1 for c in got) == 30
    cats = ["Axe", "WoodChop", "Firework", "Generator", "Handsaw"]
    rows = [dict(dataset="FSC22", file=f"{c}{i}", category=c, label=-1, fold=0, freesound_id=f"{c}{i // 2}", group=f"g{c}{i // 2}")
            for c in cats for i in range(30)]
    main = lambda *ids: [dict(freesound_id=i, group="m" + i) for i in ids]
    part = dict(train=main("Axe0", "Axe1", "Axe2"), val=main("Axe3", "Axe4", "Axe5"), test=main("Axe6", "Axe7", "Axe8"))
    for k in range(1, 6):
        tr, va = sc.split_extra(rows, part, k)
        assert tr and va and all(r["label"] == 3 for r in tr) and all(r["label"] == -1 for r in va)
        assert not sc.keys(tr) & (sc.keys(va) | sc.keys(part["val"]) | sc.keys(part["test"]))
        assert not sc.keys(va) & (sc.keys(part["train"]) | sc.keys(part["test"]))
        assert {r["category"] for r in tr} == {"Axe", "WoodChop", "Firework"} and {r["fold"] for r in va} == {k % 5 + 1}
        assert k not in {r["fold"] for r in tr + va}
    assert all(r["fold"] == 0 for r in rows)
