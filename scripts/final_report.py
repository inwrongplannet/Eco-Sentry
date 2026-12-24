#!/usr/bin/env python3
"""Markdown + JSON reports from the predictions saved by final_runner.py.

Headline figures are REAL test clips only. The arm A / V6 choice is written from
validation predictions before any test metric is computed. Safe to run at any time;
unfinished experiments are marked as such.
"""
from __future__ import annotations

import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_runner import CLASS_NAMES, EXPS, VARIANTS, complete, planned_jobs, save_json

CURRENT = {0: 0.90, 1: 0.80}
RATES = (0.01, 0.02, 0.05)


def load(work, job):
    cols = {}
    with open(work / "runs" / job / "predictions.csv") as f:
        rows = list(csv.DictReader(f))
    for k in ("split", "dataset", "file", "category"):
        cols[k] = np.array([r[k] for r in rows])
    cols["y"] = np.array([int(r["label"]) for r in rows])
    cols["p"] = np.array([[float(r[f"p_{c}"]) for c in CLASS_NAMES] for r in rows])
    cols["real"] = cols["dataset"] != "synthetic"
    return cols


def pick(d, split, real=True, dataset=None, without=None):
    m = (d["split"] == split) & (d["real"] == real)
    if dataset:
        m &= d["dataset"] == dataset
    if without:
        m &= d["dataset"] != without
    return d["y"][m], d["p"][m]


def metrics(y, p):
    if len(y) == 0:
        return None
    q = p.argmax(1)
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (y, q), 1)
    tp, sup, pred = np.diag(cm), cm.sum(1), cm.sum(0)
    rec = np.where(sup > 0, tp / np.maximum(sup, 1), np.nan)
    prec = np.where(pred > 0, tp / np.maximum(pred, 1), 0.0)
    f1 = 2 * tp / np.maximum(sup + pred, 1)
    return dict(n=int(len(y)), accuracy=float((y == q).mean()), macro_f1=float(f1[sup > 0].mean()),
                recall=rec.tolist(), precision=prec.tolist(), f1=f1.tolist(), support=sup.tolist(),
                confusion=cm.tolist(), majority=float(sup.max() / len(y)))


def threshold(y, p, c, rate):
    """Lowest threshold with at most ``rate`` of vehicle/ambient clips raising alert c."""
    bg = y >= 2
    s = np.sort(p[bg & (p.argmax(1) == c), c])[::-1]
    allowed = int(np.floor(rate * bg.sum()))
    return float(s[allowed]) if len(s) > allowed else 0.0


def alerts(y, p, c, thr):
    fire = (p.argmax(1) == c) & (p[:, c] > thr)
    return np.array([(fire & (y == c)).sum(), (y == c).sum(), (fire & (y != c)).sum(),
                     (fire & (y >= 2)).sum(), (y >= 2).sum()])


def ms(v, pct=True):
    v = np.array([x for x in v if x is not None and not np.isnan(x)], float)
    if not len(v):
        return "–"
    s = 100 if pct else 1
    return f"{v.mean() * s:.1f} ± {v.std(ddof=1) * s if len(v) > 1 else 0:.1f}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def collect(work, exp, variant, suffix=""):
    """All finished runs of one configuration, scored on real clips."""
    out = []
    for k in range(1, EXPS[exp]["runs"] + 1):
        job = f"{exp}/{variant}/run_{k}"
        if not complete(work, job):
            continue
        d = load(work, job)
        meta = json.loads((work / "runs" / job / "result.json").read_text())
        y, p = pick(d, "test" + suffix)
        yv, pv = pick(d, "val" + suffix)
        r = dict(run=k, meta=meta, test=metrics(y, p), val=metrics(yv, pv),
                 synthetic=metrics(*pick(d, "test" + suffix, real=False)),
                 no_fsc22=metrics(*pick(d, "test" + suffix, without="FSC22")),
                 datasets={n: metrics(*pick(d, "test" + suffix, dataset=n)) for n in sorted(set(d["dataset"][d["real"]]))},
                 files=sorted(d["file"][(d["split"] == "test") & d["real"]].tolist()), alerts={}, extra={})
        _, px = pick(d, "extra" + suffix)
        cx = d["category"][d["split"] == "extra" + suffix]
        for c in (0, 1):
            for name, thr in [("current", CURRENT[c])] + [(f"{int(x * 100)}%", threshold(yv, pv, c, x)) for x in RATES]:
                r["alerts"][f"{c}|{name}"] = dict(threshold=thr, counts=alerts(y, p, c, thr).tolist())
                fire = (px.argmax(1) == c) & (px[:, c] > thr) if len(px) else np.zeros(0, bool)
                r["extra"][f"{c}|{name}"] = {g: [int(fire[cx == g].sum()), int((cx == g).sum())] for g in sorted(set(cx))}
        out.append(r)
    return out


def summary_row(name, runs):
    t = [r["test"] for r in runs]
    return [name, len(runs), sum(x["n"] for x in t), ms([x["accuracy"] for x in t]), ms([x["macro_f1"] for x in t])] + \
           [ms([x["recall"][c] for x in t]) for c in range(4)]


HEAD = ["configuration", "runs", "real test clips", "accuracy %", "macro F1 %"] + [f"{c} recall %" for c in CLASS_NAMES]


def alert_table(runs):
    rows = []
    for c in (0, 1):
        for name in ["current"] + [f"{int(x * 100)}%" for x in RATES]:
            a = [r["alerts"][f"{c}|{name}"] for r in runs]
            tp, sup, fp, fbg, bg = np.sum([x["counts"] for x in a], axis=0)
            rows.append([CLASS_NAMES[c], name, ", ".join(f"{x['threshold']:.2f}" for x in a), f"{tp}/{sup} ({100 * tp / max(sup, 1):.1f}%)",
                         fp, f"{100 * tp / max(tp + fp, 1):.1f}%", f"{fbg}/{bg} ({100 * fbg / max(bg, 1):.2f}%)"])
    return table(["alert", "rule", "threshold per run", "true clips alerted", "false alerts (any class)", "precision",
                  "false alerts on vehicle/ambient"], rows)


def detail(title, runs, planned):
    if not runs:
        return f"## {title}\n\nNot finished.\n"
    s = [f"## {title}\n", f"{len(runs)} of {planned} runs finished. Real test clips only; mean ± sample SD over runs.\n",
         table(HEAD, [summary_row("all real clips", runs)])]
    s.append(table(["scored on", "accuracy %", "macro F1 %", "clips"],
                   [["always guess the most common class", ms([r["test"]["majority"] for r in runs]), "–", "–"],
                    ["without FSC22", ms([r["no_fsc22"]["accuracy"] for r in runs]), ms([r["no_fsc22"]["macro_f1"] for r in runs]),
                     sum(r["no_fsc22"]["n"] for r in runs)]]
                   + [[n, ms([r["datasets"][n]["accuracy"] for r in runs if r["datasets"].get(n)]),
                       ms([r["datasets"][n]["macro_f1"] for r in runs if r["datasets"].get(n)]),
                       sum(r["datasets"][n]["n"] for r in runs if r["datasets"].get(n))]
                      for n in sorted({n for r in runs for n, v in r["datasets"].items() if v})]
                   + ([["synthetic (separate, not in any figure above)", ms([r["synthetic"]["accuracy"] for r in runs]),
                        ms([r["synthetic"]["macro_f1"] for r in runs]), sum(r["synthetic"]["n"] for r in runs)]]
                      if all(r["synthetic"] for r in runs) else [])))
    s.append("### Per run\n\n" + table(["run", "seed", "clips", "accuracy %", "macro F1 %", "gunshot", "chainsaw", "epochs", "best epoch", "train min", "peak GB",
                                      "train clips dropped (shared recordings)"],
             [[r["run"], r["meta"]["seed"], r["test"]["n"], f"{100 * r['test']['accuracy']:.1f}", f"{100 * r['test']['macro_f1']:.1f}",
               *(f"{r['test']['confusion'][c][c]}/{r['test']['support'][c]}" for c in (0, 1)), r["meta"]["history"]["epochs_run"],
               r["meta"]["history"]["best_epoch"] + 1, f"{r['meta']['train_seconds'] / 60:.0f}", f"{r['meta']['peak_memory_gb']:.1f}",
               r["meta"]["leakage"]["dropped"]["train"]] for r in runs]))
    cm = np.sum([r["test"]["confusion"] for r in runs], axis=0)
    s.append("### Confusion matrix, pooled (rows = true class)\n\n" + table(["true"] + CLASS_NAMES, [[CLASS_NAMES[i], *cm[i]] for i in range(4)]))
    s.append("### Per class\n\n" + table(["class", "clips", "precision %", "recall %", "F1 %"],
             [[CLASS_NAMES[c], int(cm[c].sum())] + [ms([r["test"][m][c] for r in runs]) for m in ("precision", "recall", "f1")] for c in range(4)]))
    s.append("### Alerts\n\n`current` is the node's 0.90 / 0.80. The others are chosen per run on real validation clips only, then applied once to test.\n\n"
             + alert_table(runs))
    ex = {}
    for c in (0, 1):
        for name in ("current", "5%"):
            for r in runs:
                for g, (a, n) in r["extra"][f"{c}|{name}"].items():
                    e = ex.setdefault(g, {}).setdefault((c, name), [0, 0])
                    e[0] += a
                    e[1] += n
    if ex:
        ks = [(c, n) for c in (0, 1) for n in ("current", "5%")]
        s.append("### False-alarm test on untrained sounds\n\nThe same clips are scored by every run, so counts are clip-scorings, not separate clips.\n\n"
                 + table(["FSC22 class"] + [f"{CLASS_NAMES[c]} alert, {n}" for c, n in ks],
                         [[g] + [f"{v[k][0]}/{v[k][1]}" for k in ks] for g, v in ex.items()]))
    return "\n".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = f"Generated {time.strftime('%F %T')} from saved predictions.\n"
    jobs = planned_jobs()
    done = [j for j in jobs if complete(a.work, j)]

    # 1. Model choice from validation only, before any test metric exists.
    choice_path = a.out / "model_choice.json"
    need = [f"exp5/{v}/run_{k}" for v in ("arm_a", "v6_class_weighted") for k in range(1, 6)]
    if not choice_path.exists() and set(need) <= set(done):
        val = {v: [metrics(*pick(load(a.work, f"exp5/{v}/run_{k}"), "val"))["macro_f1"] for k in range(1, 6)] for v in ("arm_a", "v6_class_weighted")}
        best = max(val, key=lambda v: np.mean(val[v]))
        save_json(choice_path, dict(rule="higher mean macro F1 on real validation clips, EXP-5", validation_macro_f1=val,
                                    chosen=best, written=time.strftime("%F %T")))
    choice = json.loads(choice_path.read_text()) if choice_path.exists() else None

    res = {(e, v): collect(a.work, e, v) for e in EXPS for v in (("arm_a", "arm_b") if e == "exp2" else VARIANTS)}
    raw = {e: collect(a.work, e, "arm_b", "_no_density") for e in EXPS}
    mismatched = []
    for e in EXPS:  # every variant must be scored on exactly the same real clips
        ref = {}
        for (ee, v), runs in res.items():
            if ee == e:
                for r in runs:
                    if ref.setdefault(r["run"], r["files"]) != r["files"]:
                        mismatched.append(f"{e}/{v}/run_{r['run']}")

    def w(name, text):
        (a.out / name).write_text(text.rstrip() + "\n")

    names = {"exp2": "04_exp2.md", "exp4": "05_exp4.md", "exp5": "06_exp5.md"}
    for e, fn in names.items():
        note = "\nEXP-5 tests two UrbanSound8K folds per run; this is not the standard one-fold-out protocol.\n" if e == "exp5" else ""
        w(fn, f"# {e.upper()} arm A (no forced density)\n\n{stamp}{note}\n" + detail("Arm A", res[e, "arm_a"], EXPS[e]["runs"]))
    w("07_arm_b.md", f"# Arm B (trained with forced 25% density)\n\n{stamp}\n" + "\n".join(
        detail(f"{e.upper()}, {t}", r, EXPS[e]["runs"]) for e in EXPS
        for t, r in (("density forced on test clips", res[e, "arm_b"]), ("scored without it, as the live node runs", raw[e]))))

    ab = [f"# Ablations\n\n{stamp}\nEach variant changes one thing against arm A. Same folds, seeds and real test clips"
          f" ({'MISMATCH: ' + ', '.join(mismatched) if mismatched else 'checked: identical'}).\n",
          "V3 trains on half as many clips per epoch (no augmented copies), so it also takes fewer update steps.\n"]
    for e in ("exp5", "exp4"):
        base = {r["run"]: r for r in res[e, "arm_a"]}
        ab.append(f"## {e.upper()}\n\n" + table(HEAD, [summary_row(v, res[e, v]) for v in VARIANTS if res[e, v]]))
        rows = []
        for v in VARIANTS:
            pair = [(r["test"], base[r["run"]]["test"]) for r in res[e, v] if v != "arm_a" and r["run"] in base]
            if pair:
                f = lambda g: ms([g(x) - g(b) for x, b in pair])
                rows.append([v, f(lambda m: m["accuracy"]), f(lambda m: m["macro_f1"]), f(lambda m: m["recall"][0]), f(lambda m: m["recall"][1]),
                             f"{sum(x['accuracy'] > b['accuracy'] for x, b in pair)}/{len(pair)}"])
        ab.append("Paired difference from arm A, in points (mean ± SD over runs):\n\n"
                  + table(["variant", "accuracy", "macro F1", "gunshot recall", "chainsaw recall", "runs with higher accuracy"], rows))
    ab.append("Per-run detail\n" + "\n".join(detail(f"{e.upper()} {v}", res[e, v], EXPS[e]["runs"]) for e in ("exp5", "exp4") for v in VARIANTS if v[0] == "v"))
    w("08_ablation.md", "\n".join(ab))

    z = [f"# Synthetic-only model, EXP-1 and EXP-3\n\n{stamp}\nSeed 42. The input gain comes from the synthetic training clips, never from the test clips.\n"]
    rows = []
    for v in ("arm_a", "arm_b"):
        if complete(a.work, f"synth_only/{v}/run_1"):
            d = load(a.work, f"synth_only/{v}/run_1")
            for sfx in ("", "_no_density") if v == "arm_b" else ("",):
                for t, s, real in (("synthetic test", "test", False), ("EXP-1: all mapped ESC-50", "zero_esc50", True), ("EXP-3: all mapped UrbanSound8K", "zero_us8k", True)):
                    y, p = pick(d, s + sfx, real)
                    m = metrics(y, p)
                    al = alerts(y, p, 0, .9)
                    rows.append([v + sfx, t, m["n"], f"{100 * m['accuracy']:.1f}", f"{100 * m['macro_f1']:.1f}", f"{100 * m['majority']:.1f}",
                                 *(f"{m['confusion'][c][c]}/{m['support'][c]}" for c in range(4)), f"{al[0]} true, {al[2]} false"])
    z.append(table(["model", "scored on", "clips", "accuracy %", "macro F1 %", "most common class %"] + CLASS_NAMES + ["gunshot alerts at 0.90"], rows) if rows else "Not finished.")
    w("03_synthetic_and_zero_shot.md", "\n".join(z))

    fin = [f"# Final summary\n\n{stamp}\n{len(done)} of {len(jobs)} jobs finished"
           + ("." if len(done) == len(jobs) else ". **Incomplete: do not quote these figures yet.**") + "\n",
           "All figures are real test clips only, mean ± sample SD over runs.\n",
           table(HEAD, [summary_row(f"{e.upper()} {v}", r) for (e, v), r in res.items() if r and v in ("arm_a", "arm_b", "v6_class_weighted")]
                 + [summary_row(f"{e.upper()} arm_b, no density on test", r) for e, r in raw.items() if r]),
           "## Final EXP-5 model\n"]
    if choice:
        c = choice["chosen"]
        fin += [f"Chosen on real validation clips only: **{c}** (mean validation macro F1 "
                + ", ".join(f"{k} {100 * np.mean(v):.1f}%" for k, v in choice["validation_macro_f1"].items()) + ").\n", alert_table(res["exp5", c])]
    fin += ["## Limits\n", "- FSC22 has no official folds. The 5 folds here keep each uploader or recording series together where file names show it.",
            "- Clips shared between datasets can only be found where a Freesound ID is known; some FSC22 names have none.",
            "- EXP-5 tests two UrbanSound8K folds per run, which is not the standard protocol.",
            "- Earlier real-only results (58.7%, 57.8%, 64.5%) used different data and are not directly comparable.",
            "- Clips from public datasets, not field recordings from a deployed node."]
    if mismatched:
        fin.append(f"- **Test clips differ between variants:** {', '.join(mismatched)}")
    w("09_final_summary.md", "\n".join(fin))
    slim = {f"{e}/{v}": [{k: x for k, x in r.items() if k != "files"} for r in runs] for (e, v), runs in res.items()}
    slim |= {f"{e}/arm_b_no_density": [{k: x for k, x in r.items() if k != "files"} for r in runs] for e, runs in raw.items()}
    save_json(a.out / "metrics.json", slim)
    print(f"{len(done)}/{len(jobs)} jobs; test clips identical across variants: {not mismatched}")
    return 1 if mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
