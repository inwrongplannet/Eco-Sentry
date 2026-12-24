#!/usr/bin/env python3
"""Reports for the second plan (graded input). Real test clips only.

The design was fixed before this plan ran (DESIGN_LOCK.md in the work folder); nothing here chooses a model.
EXP-4/EXP-5 spike_input rows are the finished v6_class_weighted runs of the first plan (--first).
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

os.environ["ECOSENTRY_PLAN"] = "graded"
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_report as rep
import final_runner as fr
from final_report import HEAD, alert_table, alerts, collect, detail, load, metrics, ms, pick, summary_row, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first", type=Path, help="work folder of the first plan (default: ../final)")
    a = ap.parse_args()
    first = a.first or a.work.parent / "final"
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = f"Generated {time.strftime('%F %T')} from saved predictions.\n"
    jobs = fr.planned_jobs()
    done = [j for j in jobs if fr.complete(a.work, j)]
    res = {(e, v): collect(first, e, "v6_class_weighted") if v == "spike_input" and e != "exp2" else collect(a.work, e, v)
           for e in rep.EXPS for v in fr.GRADED}
    bad = []
    for e in rep.EXPS:  # every variant, reused ones included, must be scored on the same real clips
        ref = {}
        for v in fr.GRADED:
            bad += [f"{e}/{v}/run_{r['run']}" for r in res[e, v] if ref.setdefault(r["run"], r["files"]) != r["files"]]

    def w(name, text):
        (a.out / name).write_text(text.rstrip() + "\n")

    for e, fn in {"exp2": "04_exp2.md", "exp4": "05_exp4.md", "exp5": "06_exp5.md"}.items():
        note = "\nEXP-5 tests two UrbanSound8K folds per run; this is not the standard one-fold-out protocol.\n" if e == "exp5" else ""
        w(fn, f"# {e.upper()} final model (graded input, class-weighted loss)\n\n{stamp}{note}\n" + detail("Final model", res[e, "final"], rep.EXPS[e]["runs"]))

    ab = [f"# Ablations\n\n{stamp}\nEach variant changes one thing against the final model. Same folds, seeds and real test clips"
          f" ({'MISMATCH: ' + ', '.join(bad) if bad else 'checked: identical'}).\n",
          "no_aug trains on half as many clips per epoch, so it also takes fewer update steps.\n"
          "spike_input in EXP-4 and EXP-5 is reused from the first plan (v6_class_weighted).\n"]
    for e in ("exp5", "exp4", "exp2"):
        base = {r["run"]: r["test"] for r in res[e, "final"]}
        rows = []
        for v in fr.GRADED:
            pair = [(r["test"], base[r["run"]]) for r in res[e, v] if v != "final" and r["run"] in base]
            if pair:
                f = lambda g: ms([g(x) - g(b) for x, b in pair])
                rows.append([v, f(lambda m: m["accuracy"]), f(lambda m: m["macro_f1"]), f(lambda m: m["recall"][0]), f(lambda m: m["recall"][1]),
                             f"{sum(x['accuracy'] > b['accuracy'] for x, b in pair)}/{len(pair)}"])
        ab.append(f"## {e.upper()}\n\n" + table(HEAD, [summary_row(v, res[e, v]) for v in fr.GRADED if res[e, v]])
                  + "\nPaired difference from the final model, in points (mean ± SD over runs):\n\n"
                  + table(["variant", "accuracy", "macro F1", "gunshot recall", "chainsaw recall", "runs with higher accuracy"], rows))
    ab.append("Per-run detail\n" + "\n".join(detail(f"{e.upper()} {v}", res[e, v], rep.EXPS[e]["runs"])
                                             for e in ("exp5", "exp4", "exp2") for v in fr.GRADED if v != "final" and res[e, v]))
    w("08_ablation.md", "\n".join(ab))

    text = "Not finished."
    if fr.complete(a.work, "synth_only/final/run_1"):
        d, rows = load(a.work, "synth_only/final/run_1"), []
        for t, s, real in (("synthetic test", "test", False), ("EXP-1: all mapped ESC-50", "zero_esc50", True), ("EXP-3: all mapped UrbanSound8K", "zero_us8k", True)):
            y, p = pick(d, s, real)
            m, al = metrics(y, p), alerts(y, p, 0, .9)
            rows.append([t, m["n"], f"{100 * m['accuracy']:.1f}", f"{100 * m['macro_f1']:.1f}", f"{100 * m['majority']:.1f}",
                         *(f"{m['confusion'][c][c]}/{m['support'][c]}" for c in range(4)), f"{al[0]} true, {al[2]} false"])
        text = table(["scored on", "clips", "accuracy %", "macro F1 %", "most common class %"] + fr.CLASS_NAMES + ["gunshot alerts at 0.90"], rows)
    w("03_synthetic_and_zero_shot.md", f"# Synthetic-only final design, EXP-1 and EXP-3\n\n{stamp}\nSeed 42. Input scaling comes from the synthetic training clips only.\n\n{text}")

    fin = [f"# Final summary\n\n{stamp}\n{len(done)} of {len(jobs)} jobs finished"
           + ("." if len(done) == len(jobs) else ". **Incomplete: do not quote these figures yet.**") + "\n",
           "All figures are real test clips only, mean ± sample SD over runs. The design was fixed before any of these test scores existed.\n",
           table(HEAD, [summary_row(f"{e.upper()} {v}", res[e, v]) for e in rep.EXPS for v in ("final", "unweighted", "spike_input") if res[e, v]])]
    if res["exp5", "final"]:
        fin += ["## Alerts, EXP-5 final model\n", alert_table(res["exp5", "final"])]
    fin += ["## Limits\n",
            "- The design was chosen on EXP-5 validation clips of runs 1 to 4. Folds rotate, so those clips are test clips in other runs; scores may be slightly optimistic.",
            "- The first plan's test results were seen before this design was developed.",
            "- FSC22 has no official folds. The 5 folds here keep each uploader or recording series together where file names show it.",
            "- Clips shared between datasets can only be found where a Freesound ID is known; some FSC22 names have none.",
            "- EXP-5 tests two UrbanSound8K folds per run, which is not the standard protocol.",
            "- The first hidden layer receives graded values, not spikes.",
            "- Clips from public datasets, not field recordings from a deployed node."]
    if bad:
        fin.append(f"- **Test clips differ between variants:** {', '.join(bad)}")
    w("09_final_summary.md", "\n".join(fin))
    fr.save_json(a.out / "metrics.json", {f"{e}/{v}": [{k: x for k, x in r.items() if k != "files"} for r in runs] for (e, v), runs in res.items()})
    print(f"{len(done)}/{len(jobs)} jobs; test clips identical across variants: {not bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
