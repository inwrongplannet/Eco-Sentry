#!/usr/bin/env python3
"""Final corrected rerun: one code path for every experiment, arm and ablation.

  clips   freeze the real clip lists (CSV + SHA-256) every job must use
  cache   precompute mel-spectrograms once, shared read-only by all jobs
  jobs    print the planned job names
  run     train and score one job (resumes from its checkpoint)
  all     run every planned job, N at a time, skipping finished ones
  check   verify every planned job has a complete saved result

Jobs save predictions only. No test metric is computed here; final_report.py does
that after writing down the validation-based model choice.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, re, resource, subprocess, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from ecosentry.arch1_audio import _read_wav, extract_mel_spectrogram
from ecosentry.arch2_spikes import calibrate_input_gain, convert_mel_to_spikes, normalize_mel_input
from ecosentry.arch3_dataset import apply_forest_normalization, create_augmented_dataset
from ecosentry.arch4_training import softmax, train_snn
from ecosentry.config import CLASS_MAP, CLASS_NAMES, DatasetConfig, EcoSentryConfig, SNNConfig
from ecosentry.fast_snn import FastSpikingNetwork
from ecosentry.improved_snn import ImprovedSpikingNetwork
from ecosentry.synth import build_corpus
from esc50_loader import CATEGORY_TO_CLASS as ESC_MAP
from urbansound8k_loader import CATEGORY_TO_CLASS as US_MAP

CFG = EcoSentryConfig()
DCFG = DatasetConfig()
SEL_SEED = 42
FIELDS = ["dataset", "file", "category", "label", "fold", "freesound_id", "group"]

# FSC22 "Class Name" -> class, compared with spaces/punctuation removed and lowercased.
FSC_TRAIN = {
    "gunshot": "gunshot", "chainsaw": "chainsaw",
    "vehicleengine": "vehicle", "helicopter": "vehicle",
    "fire": "ambient", "rain": "ambient", "wind": "ambient", "thunderstorm": "ambient",
    "waterdrops": "ambient", "birdchirping": "ambient", "insect": "ambient", "frog": "ambient",
}
# Never trained on: similar-sounding forest events, scored only for false alarms.
FSC_EXTRA = {"axe", "handsaw", "woodchop", "generator", "firework"}

EXPS = {  # synthetic clips, epochs, runs
    "exp2": dict(synth=600, epochs=120, runs=5),
    "exp4": dict(synth=600, epochs=60, runs=10, cap=60),
    "exp5": dict(synth=1200, epochs=120, runs=5, cap=400),
}
VARIANTS = {
    "arm_a": {}, "arm_b": {"density": True},
    "v1_no_synth": {"synth": False}, "v2_synth_only": {"real": False},
    "v3_no_aug": {"augment": False}, "v4_no_bandpass": {"bandpass": False},
    "v6_class_weighted": {"weighted": True},
}
# Second plan (ECOSENTRY_PLAN=graded): the design picked by screen_improvements.py on validation clips.
# Every ablation changes one thing against "final". spike_input is v6_class_weighted under its new role:
# trained here for EXP-2 only, reused from the first plan for EXP-4 and EXP-5.
_FINAL = {"graded": True, "weighted": True}
GRADED = {
    "final": _FINAL, "unweighted": {"graded": True}, "spike_input": {"weighted": True},
    "no_synth": _FINAL | {"synth": False}, "synth_only": _FINAL | {"real": False},
    "no_aug": _FINAL | {"augment": False}, "no_bandpass": _FINAL | {"bandpass": False},
}
PLAN = os.environ.get("ECOSENTRY_PLAN", "spikes")
if PLAN not in ("spikes", "graded"):
    raise SystemExit(f"unknown ECOSENTRY_PLAN {PLAN!r}")


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def planned_jobs() -> List[str]:
    jobs = []
    if PLAN == "graded":
        for e in ("exp5", "exp4", "exp2"):
            vs = ("final", "unweighted", "spike_input") if e == "exp2" else [v for v in GRADED if v != "spike_input"]
            jobs += [f"{e}/{v}/run_{k}" for v in vs for k in range(1, EXPS[e]["runs"] + 1)]
        return jobs + ["synth_only/final/run_1"]
    for e in ("exp5", "exp4", "exp2"):  # longest first
        for v in (("arm_a", "arm_b") if e == "exp2" else VARIANTS):
            jobs += [f"{e}/{v}/run_{k}" for k in range(1, EXPS[e]["runs"] + 1)]
    return jobs + ["synth_only/arm_a/run_1", "synth_only/arm_b/run_1"]


def shard_jobs(shard: str) -> List[str]:
    """Jobs for server ``i/n``. One experiment+run stays together, so its variants share a server and its cache."""
    i, n = (int(x) for x in shard.split("/"))
    cost = {"exp5": 3.6, "exp4": 0.95, "exp2": 0.5, "synth_only": 0.2}  # relative clip-epochs
    groups: Dict[tuple, list] = {}
    for j in planned_jobs():
        groups.setdefault((j.split("/")[0], j.split("/")[2]), []).append(j)
    load, out = [0.0] * n, [[] for _ in range(n)]
    for g in sorted(groups, key=lambda g: -cost[g[0]]):
        k = load.index(min(load))
        load[k] += cost[g[0]]
        out[k] += groups[g]
    return out[i - 1]


# ---------------------------------------------------------------- clip lists

def esc_rows(root: Path) -> List[dict]:
    with open(root / "meta/esc50.csv") as f:
        return [dict(dataset="ESC-50", file=f"audio/{r['filename']}", category=r["category"],
                     label=CLASS_MAP[ESC_MAP[r["category"]]], fold=int(r["fold"]),
                     freesound_id=r["src_file"], group=r["src_file"])
                for r in csv.DictReader(f) if r["category"] in ESC_MAP]


def us_rows(root: Path) -> List[dict]:
    with open(root / "UrbanSound8K.csv") as f:
        return [dict(dataset="UrbanSound8K", file=f"fold{r['fold']}/{r['slice_file_name']}", category=r["class"],
                     label=CLASS_MAP[US_MAP[r["class"]]], fold=int(r["fold"]),
                     freesound_id=r["fsID"], group=r["fsID"])
                for r in csv.DictReader(f) if r["class"] in US_MAP]


def cap_even(rows: List[dict], cap: int) -> List[dict]:
    """Cap each category evenly over folds; top up short folds from the rest."""
    out = []
    for cat in sorted({r["category"] for r in rows}):
        rng = np.random.default_rng([SEL_SEED, zlib.crc32(cat.encode())])  # hash() varies per process
        pools = {}
        for f in range(1, 11):
            pool = sorted((r for r in rows if r["category"] == cat and r["fold"] == f), key=lambda r: r["file"])
            pools[f] = [pool[i] for i in rng.permutation(len(pool))]
        want = {f: cap // 10 + (f <= cap % 10) for f in pools}
        out += [r for f in pools for r in pools[f][:want[f]]]
        rest = [r for f in pools for r in pools[f][want[f]:]]
        short = cap - sum(min(want[f], len(pools[f])) for f in pools)
        out += [rest[i] for i in rng.permutation(len(rest))[:max(short, 0)]]
    return out


def fsc_source(name: str):
    """(Freesound ID, group) from an FSC22 source name: uploader if named, else the ID, else the name series."""
    m = re.match(r"(\d{4,})(?=[._]|$)(?:_+\(\d+\))?(?:_+([^_].*?)__)?", name)
    if m:
        return m.group(1), f"user:{m.group(2)}" if m.group(2) else f"id:{m.group(1)}"
    stem = re.sub(r"(\.(wav|mp3|flac|ogg|aiff?|m4a))+$", "", name.lower())
    return "", "series:" + (re.sub(r"[^a-z]+", " ", stem).strip() or stem)


def fsc_rows(root: Path):
    meta = next((root / "Metadata").glob("*.csv"))
    train, extra, unused = [], [], {}
    with open(meta, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            name = norm_name(r["Class Name"])
            src = r["Source File Name"].strip()
            fid, group = fsc_source(src)
            row = dict(dataset="FSC22", file=f"Audios/{r['Dataset File Name']}", category=r["Class Name"], label=-1,
                       fold=0, freesound_id=fid, group=group)
            if name in FSC_TRAIN:
                row["label"] = CLASS_MAP[FSC_TRAIN[name]]
                train.append(row)
            elif name in FSC_EXTRA:
                extra.append(row)
            else:
                unused[r["Class Name"]] = unused.get(r["Class Name"], 0) + 1
    have = {norm_name(r["category"]) for r in train + extra}
    missing = (set(FSC_TRAIN) | FSC_EXTRA) - have
    if missing:
        raise SystemExit(f"FSC22 class names not found: {sorted(missing)}; unused names: {sorted(unused)}")
    assign_group_folds(train)
    return train, extra, unused


def assign_group_folds(rows: List[dict], n: int = 5) -> None:
    """Keep each uploader/series in one fold, balancing class counts (largest groups first)."""
    parent: Dict[str, str] = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            a = parent[a]
        return a
    for r in rows:  # also join groups that share a Freesound ID
        if r["freesound_id"]:
            parent[find(r["group"])] = find("id:" + r["freesound_id"])
    groups: Dict[str, list] = {}
    for r in rows:
        groups.setdefault(find(r["group"]), []).append(r)
    order = sorted(groups)
    np.random.default_rng(SEL_SEED).shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))
    count = np.zeros((n, len({r["category"] for r in rows})))
    cats = {c: i for i, c in enumerate(sorted({r["category"] for r in rows}))}
    for g in order:
        v = np.bincount([cats[r["category"]] for r in groups[g]], minlength=len(cats))
        best = min(range(n), key=lambda f: (((count[f] + v) ** 2 - count[f] ** 2).sum(), f))
        count[best] += v
        for r in groups[g]:
            r["fold"] = best + 1


def write_clips(path: Path, rows: List[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["dataset"], r["file"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_clips(work: Path, name: str) -> List[dict]:
    path = work / "clips" / f"{name}.csv"
    want = json.loads((work / "clips/checksums.json").read_text())[name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise RuntimeError(f"{path} changed after it was frozen")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"], r["fold"] = int(r["label"]), int(r["fold"])
    return rows


def cmd_clips(a) -> None:
    esc, us = esc_rows(a.esc50), us_rows(a.us8k)
    fsc, extra, unused = fsc_rows(a.fsc22) if a.fsc22 else ([], [], {})
    lists = {"exp2": esc + fsc, "exp4": esc + cap_even(us, 60) + fsc, "exp5": esc + cap_even(us, 400) + fsc,
             "extra": extra, "zero_esc50": esc, "zero_us8k": us, "all": esc + us + fsc + extra}
    sums = {n: write_clips(a.work / "clips" / f"{n}.csv", r) for n, r in lists.items()}
    save_json(a.work / "clips/checksums.json", sums)
    save_json(a.work / "clips/fsc22_unused.json", unused)
    print({n: len(r) for n, r in lists.items()}, "unused FSC22:", unused)


# ---------------------------------------------------------------- features

def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def _mel(audio, sr):
    return [np.asarray(extract_mel_spectrogram(audio, CFG.audio, sr, DCFG.n_frames, use_bandpass=b), np.float32)
            for b in (True, False)]


def _mel_file(path: str):
    return _mel(*_read_wav(Path(path)))


def _save_mels(mels, n: int, prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    shape = (n, DCFG.n_frames, CFG.audio.n_mels)
    tmp = [prefix.with_name(f"{prefix.name}_{t}.tmp.npy") for t in ("bp", "nobp")]
    out = [np.lib.format.open_memmap(p, "w+", np.float32, shape) for p in tmp]
    for i, pair in enumerate(mels):
        out[0][i], out[1][i] = pair
    del out
    for p, t in zip(tmp, ("bp", "nobp")):
        p.replace(prefix.with_name(f"{prefix.name}_{t}.npy"))


def _synth_cache(work: str, seed: int, n: int) -> str:
    prefix = Path(work) / "cache" / f"synth_{seed}_{n}"
    if not prefix.with_name(prefix.name + "_meta.json").exists():
        corpus = build_corpus(DCFG, duration_s=10.0, sr=CFG.audio.sample_rate, seed=seed, n_samples=n)
        _save_mels((_mel(s.audio, s.sample_rate) for s in corpus), len(corpus), prefix)
        save_json(prefix.with_name(prefix.name + "_meta.json"),
                  [dict(label=int(s.label), forest=s.forest, category=s.source) for s in corpus])
    return prefix.name


def cmd_cache(a) -> None:
    roots = {"ESC-50": a.esc50, "UrbanSound8K": a.us8k, "FSC22": a.fsc22}
    rows = read_clips(a.work, "all")
    need = sorted({(41 + int(k.split("_")[1]), EXPS.get(e, {"synth": 600})["synth"])
                   for e, _, k in (j.split("/") for j in shard_jobs(a.shard))})
    with ProcessPoolExecutor(a.parallel) as ex:
        synth = [ex.submit(_synth_cache, str(a.work), seed, n) for seed, n in need]
        if not (a.work / "cache/real_nobp.npy").exists():
            files = [str(roots[r["dataset"]] / r["file"]) for r in rows]
            _save_mels(ex.map(_mel_file, files, chunksize=16), len(files), a.work / "cache/real")
        for s in synth:
            print("cached", s.result(), flush=True)
    print("cached", len(rows), "real clips", flush=True)


# ---------------------------------------------------------------- one job

def nxt(f: int, n: int) -> int:
    return f % n + 1


def folds_for(exp: str, k: int) -> Dict[str, tuple]:
    """dataset -> (test folds, validation folds)."""
    f5 = (k - 1) % 5 + 1
    out = {"ESC-50": ([f5], [nxt(f5, 5)]), "FSC22": ([f5], [nxt(f5, 5)])}
    us = [2 * k - 1, 2 * k] if exp == "exp5" else [k]
    if exp != "exp2":
        out["UrbanSound8K"] = (us, [nxt(us[-1], 10)])
    return out


def split_real(rows: List[dict], exp: str, k: int):
    """Official-fold split, then drop recordings shared with a later partition."""
    folds = folds_for(exp, k)
    part = {"train": [], "val": [], "test": []}
    for r in rows:
        te, va = folds[r["dataset"]]
        part["test" if r["fold"] in te else "val" if r["fold"] in va else "train"].append(r)

    def keys(rs):  # Freesound ID across datasets; uploader/series within FSC22
        return {r["freesound_id"] for r in rs if r["freesound_id"]} | {r["group"] for r in rs}
    before = {p: len(v) for p, v in part.items()}
    part["val"] = [r for r in part["val"] if not ({r["freesound_id"], r["group"]} & keys(part["test"]))]
    held = keys(part["test"]) | keys(part["val"])
    part["train"] = [r for r in part["train"] if not ({r["freesound_id"], r["group"]} & held)]
    t, v, e = (keys(part[p]) for p in ("train", "val", "test"))
    if t & v or t & e or v & e:
        raise RuntimeError("recording overlap left after filtering")
    return part, {"before": before, "after": {p: len(x) for p, x in part.items()},
                  "dropped": {p: before[p] - len(part[p]) for p in part}, "overlap_after": 0}


class Store:
    def __init__(self, work: Path, bandpass: bool):
        self.work, self.tag = work, "bp" if bandpass else "nobp"
        self.real = np.load(work / f"cache/real_{self.tag}.npy", mmap_mode="r")
        self.index = {(r["dataset"], r["file"]): i for i, r in enumerate(read_clips(work, "all"))}

    def synth(self, seed: int, n: int):
        p = f"synth_{seed}_{n}"
        meta = json.loads((self.work / f"cache/{p}_meta.json").read_text())
        mm = np.load(self.work / f"cache/{p}_{self.tag}.npy", mmap_mode="r")
        return [dict(dataset="synthetic", file=f"{p}_{i}", fold="", freesound_id="", group="", mel=mm[i], **m)
                for i, m in enumerate(meta)]

    def attach(self, rows):
        return [dict(r, forest="mixed", mel=self.real[self.index[r["dataset"], r["file"]]]) for r in rows]


def calibrate_gain(train: List[dict], n: int = 12) -> float:
    pick = np.random.default_rng(42).choice(len(train), size=min(n, len(train)), replace=False)
    return float(np.median([calibrate_input_gain(normalize_mel_input(np.asarray(train[i]["mel"]), CFG.audio.db_floor),
                                                 DCFG.target_firing_rate, CFG.spikes) for i in pick]))


def encode(clips: List[dict], gain: float) -> np.ndarray:
    out = np.empty((len(clips), DCFG.n_frames, CFG.audio.n_mels, 1), np.float32)
    for i, c in enumerate(clips):
        out[i] = convert_mel_to_spikes(np.asarray(c["mel"]), CFG.spikes, db_floor=CFG.audio.db_floor, gain=gain)["spikes"]
    return out


def drive(clip) -> np.ndarray:
    return normalize_mel_input(np.asarray(clip["mel"]), CFG.audio.db_floor)


def band_stats(train: List[dict]):
    """Per-band mean and SD of the log-mel level over non-silent training frames."""
    n, s, q = 0, 0.0, 0.0
    for c in train:
        d = drive(c).astype(np.float64)
        d = d[d.max(axis=1) > 0]
        n, s, q = n + len(d), s + d.sum(0), q + (d * d).sum(0)
    m = s / n
    return m.astype(np.float32), np.sqrt(np.maximum(q / n - m * m, 1e-6)).astype(np.float32)


def encode_graded(clips: List[dict], stats) -> np.ndarray:
    """Standardised log-mel levels instead of input spikes; silent or padded frames stay zero."""
    out = np.zeros((len(clips), DCFG.n_frames, CFG.audio.n_mels, 1), np.float32)
    for i, c in enumerate(clips):
        d = drive(c)
        on = d.max(axis=1) > 0
        out[i, on, :, 0] = (d[on] - stats[0]) / stats[1]
    return out


def density(x, clips, seed):
    return apply_forest_normalization(x, [c["forest"] for c in clips], DCFG, rng=np.random.default_rng(seed))


def run_job(work: Path, job: str, epochs: int = 0) -> None:
    out = work / "runs" / job
    if (out / "result.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    exp, variant, k = job.split("/")
    k = int(k.split("_")[1])
    opt = dict(synth=True, real=True, augment=True, bandpass=True, density=False, weighted=False,
               graded=False) | (VARIANTS | GRADED)[variant]
    seed = 41 + k
    store = Store(work, opt["bandpass"])
    spec = EXPS.get(exp, dict(synth=600, epochs=120))

    syn = store.synth(seed, spec["synth"])
    perm = np.random.default_rng(seed).permutation(len(syn))
    a, b = int(round(.6 * len(syn))), int(round(.8 * len(syn)))
    syn = {"train": [syn[i] for i in perm[:a]], "val": [syn[i] for i in perm[a:b]], "test": [syn[i] for i in perm[b:]]}
    leak = None
    real = {"train": [], "val": [], "test": []}
    if exp != "synth_only":
        real, leak = split_real(read_clips(work, exp), exp, k)
        real = {p: store.attach(r) for p, r in real.items()}
    use = lambda p: (syn[p] if opt["synth"] else []) + (real[p] if opt["real"] else [])
    train, val = use("train"), use("val")
    score = {"val": val if opt["real"] else val + real["val"],
             "test": (syn["test"] if opt["synth"] else []) + real["test"],
             "extra": store.attach(read_clips(work, "extra"))}
    if exp == "synth_only":
        score |= {"zero_esc50": store.attach(read_clips(work, "zero_esc50")),
                  "zero_us8k": store.attach(read_clips(work, "zero_us8k"))}

    gain, stats = (None, band_stats(train)) if opt["graded"] else (calibrate_gain(train), None)
    enc = (lambda cs: encode_graded(cs, stats)) if opt["graded"] else (lambda cs: encode(cs, gain))
    x, xv = enc(train), enc(val)
    y, yv = (np.array([c["label"] for c in s], np.int64) for s in (train, val))
    rate = None if opt["graded"] else float(x.mean())
    if opt["density"]:
        x, xv = density(x, train, seed + 10), density(xv, val, seed + 20)
    if opt["augment"]:
        x, y = create_augmented_dataset(x, y, replace(DCFG, seed=seed))
    counts = np.bincount(y, minlength=4)
    weights = len(y) / (4.0 * np.maximum(counts, 1)) if opt["weighted"] else None
    scfg = SNNConfig(seed=seed, epochs=epochs or spec["epochs"])
    model, hist = train_snn(x, y, xv, yv, scfg, model=(ImprovedSpikingNetwork if opt["graded"] else FastSpikingNetwork)(scfg),
                            checkpoint_path=out / "checkpoint.npz", class_weights=weights)
    del x, xv
    model.metadata = {"spike_gain": gain, "job": job} if gain else {"band_mean": stats[0].tolist(), "band_sd": stats[1].tolist(), "job": job}
    model.save(out / "model.npz")

    modes = [("", True), ("_no_density", False)] if opt["density"] else [("", False)]
    with open(out / "predictions.tmp", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["split", "dataset", "file", "category", "fold", "freesound_id", "label"] + [f"p_{c}" for c in CLASS_NAMES])
        for si, (name, clips) in enumerate(score.items()):
            for s in range(0, len(clips), 256):
                chunk = clips[s:s + 256]
                raw = enc(chunk)
                for suffix, forced in modes:
                    xs = density(raw, chunk, [seed, si, s]) if forced else raw
                    p = softmax(model.predict_logits(xs))
                    for c, q in zip(chunk, p):
                        w.writerow([name + suffix, c["dataset"], c["file"], c["category"], c["fold"], c["freesound_id"],
                                    c["label"]] + [f"{v:.7g}" for v in q])
    (out / "predictions.tmp").replace(out / "predictions.csv")
    comp = {n: {d: np.bincount([c["label"] for c in cs if c["dataset"] == d], minlength=4).tolist()
                for d in sorted({c["dataset"] for c in cs})} for n, cs in (("train", train), ("val", val), ("test", score["test"]))}
    save_json(out / "result.json", dict(
        job=job, seed=seed, options=opt, gain=gain, natural_firing_rate=rate, leakage=leak, composition=comp,
        class_weights=None if weights is None else weights.tolist(), n_train_augmented=int(len(y)),
        history=hist.to_dict(), train_seconds=hist.seconds, job_seconds=time.time() - started,
        peak_memory_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576,
        clip_checksums=json.loads((work / "clips/checksums.json").read_text())))
    print(f"done {job}: {hist.epochs_run} epochs, {hist.seconds:.0f} s", flush=True)


# ---------------------------------------------------------------- queue

def complete(work: Path, job: str) -> bool:
    d = work / "runs" / job
    return all((d / f).exists() for f in ("result.json", "predictions.csv", "model.npz"))


def cmd_all(a) -> int:
    jobs = shard_jobs(a.shard)
    todo = [j for j in jobs if not complete(a.work, j)]
    running, tries, failed = {}, {}, []
    while todo or running:
        while todo and len(running) < a.parallel:
            j = todo.pop(0)
            log = a.work / "logs" / (j.replace("/", "_") + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", __file__, "run", "--work", str(a.work), "--job", j, "--epochs", str(a.epochs)]
            running[j] = subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT)
            tries[j] = tries.get(j, 0) + 1
        time.sleep(2)
        for j, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[j]
            if not complete(a.work, j):
                print(f"FAILED {j} (attempt {tries[j]}, exit {p.returncode})", flush=True)
                (todo if tries[j] < 3 else failed).append(j)
            else:
                print(f"{time.strftime('%F %T')} finished {j}; {len(todo)} waiting, {len(running)} running", flush=True)
        save_json(a.work / "progress.json", dict(time=time.strftime("%F %T"), running=list(running), waiting=todo,
                                                 failed=failed, finished=sum(complete(a.work, j) for j in jobs), planned=len(jobs)))
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["clips", "cache", "jobs", "run", "all", "check"])
    ap.add_argument("--work", type=Path, required=True)
    for d in ("esc50", "us8k", "fsc22"):
        ap.add_argument(f"--{d}", type=Path)
    ap.add_argument("--job")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--shard", default="1/1", help="i/n: this server's share of the jobs")
    ap.add_argument("--epochs", type=int, default=0, help="override, for tests only")
    a = ap.parse_args()
    if a.cmd == "clips":
        cmd_clips(a)
    elif a.cmd == "cache":
        cmd_cache(a)
    elif a.cmd == "jobs":
        print("\n".join(shard_jobs(a.shard)))
    elif a.cmd == "run":
        run_job(a.work, a.job, a.epochs)
    elif a.cmd == "all":
        return cmd_all(a)
    else:
        jobs = shard_jobs(a.shard)
        missing = [j for j in jobs if not complete(a.work, j)]
        print(f"{len(jobs) - len(missing)}/{len(jobs)} complete", *missing, sep="\n")
        return 1 if missing else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
