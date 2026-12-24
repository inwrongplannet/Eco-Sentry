#!/usr/bin/env python3
"""Compare design ideas on EXP-5 VALIDATION clips. Never loads or scores this run's test clips.

  run     --work W --job memory/run_1      train one idea (resumes from its checkpoint)
  report  --work W [--runs 1,2,3,4]        compare with the finished class-weighted baseline
  fixes   --work W --base B                compare the training-data fixes with B/runs/exp5/final
Everything except the named idea matches exp5/v6_class_weighted (folds, seeds, loss, augmentation);
the fixes match exp5/final (graded input) in the same way.
"""
from __future__ import annotations

import argparse, csv, sys, time
from dataclasses import replace

import final_runner as fr  # also pins math libraries to one thread
import numpy as np
from ecosentry.improved_snn import ImprovedSpikingNetwork

IDEAS = {
    "memory": dict(memory=True), "peak": dict(peak=True), "graded": dict(graded=True),
    "all_three": dict(memory=True, peak=True, graded=True),
}
# Training-data fixes on top of graded input. saw: synthetic chainsaws kept per real chainsaw (None = all).
# lookalike: also train on axe, wood-chopping and firework clips as "ambient".
FIXES = {
    "few_saw": dict(graded=True, saw=1.0), "no_saw": dict(graded=True, saw=0.0),
    "lookalike": dict(graded=True, lookalike=True), "few_saw_lookalike": dict(graded=True, saw=1.0, lookalike=True),
    "no_saw_lookalike": dict(graded=True, saw=0.0, lookalike=True),
}
LOOKALIKE = {"axe", "woodchop", "firework"}  # generator and handsaw stay untrained, to test unfamiliar sounds


def keys(rows):
    return {r["freesound_id"] for r in rows if r["freesound_id"]} | {r["group"] for r in rows}


def split_extra(rows, part, k):
    """Forest lookalikes: (training clips, held-out validation clips), sharing no recording with each other, with the
    main clips they must not touch, or with fold k, which is kept back as a future test fold."""
    rows = [dict(r) for r in rows]
    fr.assign_group_folds(rows)
    te, va = fr.folds_for("exp5", k)["FSC22"]
    free = lambda r, held: not ({r["freesound_id"], r["group"]} & held)
    test = [r for r in rows if r["fold"] in te]
    val = [r for r in rows if r["fold"] in va and free(r, keys(part["train"]) | keys(part["test"]) | keys(test))]
    held = keys(part["val"]) | keys(part["test"]) | keys(val) | keys(test)
    train = [dict(r, label=fr.CLASS_MAP["ambient"]) for r in rows
             if r["fold"] not in te + va and fr.norm_name(r["category"]) in LOOKALIKE and free(r, held)]
    return train, val


def limit_saws(syn, real, ratio):
    """Keep the first ratio x (real chainsaws) synthetic chainsaws; all other synthetic clips stay."""
    saw, left, out = fr.CLASS_MAP["chainsaw"], round(ratio * sum(r["label"] == fr.CLASS_MAP["chainsaw"] for r in real)), []
    for c in syn:
        if c["label"] == saw:
            left -= 1
            if left < 0:
                continue
        out.append(c)
    return out


def run(work, job, epochs=0):
    idea, k = job.split("/")
    k, opt = int(k.split("_")[1]), dict(memory=False, peak=False, graded=False, saw=None, lookalike=False) | (IDEAS | FIXES)[idea]
    out = work / "screen" / job
    if (out / "result.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    seed, spec, store = 41 + k, fr.EXPS["exp5"], fr.Store(work, True)
    syn = store.synth(seed, spec["synth"])
    perm = np.random.default_rng(seed).permutation(len(syn))
    a, b = int(round(.6 * len(syn))), int(round(.8 * len(syn)))
    part, _ = fr.split_real(fr.read_clips(work, "exp5"), "exp5", k)
    syn = {"train": [syn[i] for i in perm[:a]], "val": [syn[i] for i in perm[a:b]]}
    if opt["saw"] is not None:
        syn = {p: limit_saws(c, part[p], opt["saw"]) for p, c in syn.items()}
    extra_train, extra_val = split_extra(fr.read_clips(work, "extra"), part, k) if idea in FIXES else ([], [])
    train = syn["train"] + store.attach(part["train"] + (extra_train if opt["lookalike"] else []))
    val = syn["val"] + store.attach(part["val"])
    extra_val = store.attach(extra_val)
    del part  # the test clips go no further
    if opt["graded"]:
        prep = fr.band_stats(train)
        enc = lambda clips: fr.encode_graded(clips, prep)
    else:
        prep = fr.calibrate_gain(train)
        enc = lambda clips: fr.encode(clips, prep)
    x, xv = enc(train), enc(val)
    y, yv = (np.array([c["label"] for c in s], np.int64) for s in (train, val))
    counts = {d: np.bincount([c["label"] for c in train if c["dataset"] == d], minlength=4).tolist()
              for d in sorted({c["dataset"] for c in train})}
    x, y = fr.create_augmented_dataset(x, y, replace(fr.DCFG, seed=seed))
    w = len(y) / (4.0 * np.maximum(np.bincount(y, minlength=4), 1))
    cfg = fr.SNNConfig(seed=seed, epochs=epochs or spec["epochs"])
    net = ImprovedSpikingNetwork(cfg, memory=opt["memory"], peak=opt["peak"])
    net, hist = fr.train_snn(x, y, xv, yv, cfg, model=net, checkpoint_path=out / "checkpoint.npz", class_weights=w)
    p = fr.softmax(net.predict_logits(xv))
    pe = fr.softmax(net.predict_logits(enc(extra_val))) if extra_val else []
    with open(out / "val.csv", "w", newline="") as f:
        o = csv.writer(f, lineterminator="\n")
        o.writerow(["split", "dataset", "file", "category", "label"] + [f"p_{c}" for c in fr.CLASS_NAMES])
        for split, cs, ps in (("val", val, p), ("extra", extra_val, pe)):
            for c, q in zip(cs, ps):
                o.writerow([split, c["dataset"], c["file"], c["category"], c["label"]] + [f"{v:.7g}" for v in q])
    net.metadata = {"job": job, "options": opt, "input": [np.asarray(s).tolist() for s in (prep if opt["graded"] else [prep])]}
    net.save(out / "model.npz")
    fr.save_json(out / "result.json", dict(job=job, options=opt, train_clips=counts, history=hist.to_dict(), parameters=net.n_parameters))
    print("done", job, hist.epochs_run, "epochs", round(hist.seconds), "s", flush=True)


def scores(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and r["dataset"] != "synthetic"]
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([[float(r[f"p_{c}"]) for c in fr.CLASS_NAMES] for r in rows])
    q = p.argmax(1)
    tp = np.array([((y == c) & (q == c)).sum() for c in range(4)])
    n, m = np.bincount(y, minlength=4), np.bincount(q, minlength=4)
    # share of gunshots alerted when at most 5% of vehicle/ambient clips alert (threshold fitted here: ranking quality only)
    thr = np.quantile(p[y >= 2, 0], 0.95)
    return [r["file"] for r in rows], [100 * tp.sum() / len(y), 100 * np.mean(2 * tp / np.maximum(n + m, 1)),
                                       *(100 * tp / n), 100 * np.mean(p[y == 0, 0] > thr), 100 * np.mean(p[y == 0, 0] > 0.9)]


def report(work, runs):
    base = {k: scores(work / f"runs/exp5/v6_class_weighted/run_{k}/predictions.csv") for k in runs}
    print("Real validation clips only, mean ± SD over runs", runs)
    print("idea | runs | accuracy | macro F1 | gunshot | chainsaw | vehicle | ambient | gunshots at 5% false alerts | gunshots over 0.90")
    for idea in ["baseline", *IDEAS]:
        got = base if idea == "baseline" else {k: scores(p) for k in runs if (p := work / f"screen/{idea}/run_{k}/val.csv").exists()}
        if not got:
            continue
        assert all(got[k][0] == base[k][0] for k in got), "validation clips differ from the baseline"
        s = np.array([v[1] for v in got.values()])
        sd = s.std(0, ddof=1) if len(s) > 1 else s[0] * 0
        print(idea, "|", len(s), "|", " | ".join(f"{m:.1f} ± {d:.1f}" for m, d in zip(s.mean(0), sd)))
        if idea != "baseline":
            d = s[:, :2] - np.array([base[k][1][:2] for k in got])
            print("   vs baseline per run: accuracy", np.round(d[:, 0], 1).tolist(), " macro F1", np.round(d[:, 1], 1).tolist())


def table(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in ("val", "extra") and r["dataset"] != "synthetic"]
    return {(r["split"], r["dataset"], r["file"]): (r["category"], int(r["label"]), [float(r[f"p_{c}"]) for c in fr.CLASS_NAMES])
            for r in rows}


FIX_COLS = ["accuracy", "macro F1", "gunshot recall", "chainsaw recall", "chainsaw precision", "vehicle recall", "ambient recall",
            "gunshots over 0.90", "gunshots at 5% false alerts", "lookalikes over 0.90", "lookalikes at 5% limit", "lookalikes called gunshot",
            "handsaw/generator called gunshot or chainsaw"]


def fix_scores(t):
    main = [v for key, v in t.items() if key[0] == "val"]
    y, p = np.array([v[1] for v in main]), np.array([v[2] for v in main])
    q = p.argmax(1)
    tp, n, m = (np.array([(((y == c) & (q == c)), y == c, q == c)[i].sum() for c in range(4)]) for i in range(3))
    thr = np.quantile(p[y >= 2, 0], 0.95)
    look = lambda known: np.array([v[2] for key, v in t.items() if key[0] == "extra" and (fr.norm_name(v[0]) in LOOKALIKE) == known]).reshape(-1, 4)  # may be empty
    a, b = look(True), look(False)
    return 100 * np.array([tp.sum() / len(y), np.mean(2 * tp / np.maximum(n + m, 1)), tp[0] / n[0], tp[1] / n[1], tp[1] / max(m[1], 1),
                           tp[2] / n[2], tp[3] / n[3], np.mean(p[y == 0, 0] > .9), np.mean(p[y == 0, 0] > thr),
                           np.mean(a[:, 0] > .9), np.mean(a[:, 0] > thr), np.mean(a.argmax(1) == 0), np.mean(b.argmax(1) < 2)])


def report_fixes(work, base, runs):
    """Baseline = exp5/final, which never trained on any lookalike; every row is scored on the same clips."""
    print("Real validation clips only, mean ± SD over runs", runs)
    ref = {}
    for idea in ["baseline", *FIXES]:
        got = {}
        for k in runs:
            b = table(base / f"runs/exp5/final/run_{k}/predictions.csv")
            mine = {i: table(p) for i in FIXES if (p := work / f"screen/{i}/run_{k}/val.csv").exists()}
            if not mine or idea != "baseline" and idea not in mine:
                continue
            want = set(next(iter(mine.values())))
            assert all(set(t) == want for t in mine.values()) and want <= set(b), "clips differ between ideas"
            assert {key for key in b if key[0] == "val"} == {key for key in want if key[0] == "val"}, "validation clips differ from the baseline"
            got[k] = fix_scores({key: b[key] for key in want} if idea == "baseline" else mine[idea])
        if idea == "baseline":
            ref = got
        if not got:
            continue
        s = np.array(list(got.values()))
        sd = s.std(0, ddof=1) if len(s) > 1 else s[0] * 0
        print(f"\n{idea} ({len(s)} runs)")
        for i, c in enumerate(FIX_COLS):
            d = "" if idea == "baseline" else f"   change per run {np.round([got[k][i] - ref[k][i] for k in got], 1).tolist()}"
            print(f"  {c}: {s[:, i].mean():.1f} ± {sd[i]:.1f}{d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report", "fixes"])
    ap.add_argument("--work", type=fr.Path, required=True)
    ap.add_argument("--job")
    ap.add_argument("--base", type=fr.Path, help="fixes: work folder holding runs/exp5/final")
    ap.add_argument("--runs", default="1,2,3,4")
    ap.add_argument("--epochs", type=int, default=0, help="override, for tests only")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.work, a.job, a.epochs)
    elif a.cmd == "fixes":
        report_fixes(a.work, a.base, [int(k) for k in a.runs.split(",")])
    else:
        report(a.work, [int(k) for k in a.runs.split(",")])
