"""Evaluation over repeated calibration/evaluation resplits of one cohort.

Pool     calib + test patients of the split (default), or all patients (--pool all, used for cross-cohort transfer).
Resplits split "fixed" = the original calib / test; splits 0..B-1 = numpy default_rng(0) permutations of the pool,
         first n_calib patients calibrate, the rest are evaluated. The same permutations are used for every model.
Methods  groups of models from models.json; the seeds of a group are evaluated separately and averaged per split.
Operating points
  crc    class-wise CRC at each alpha (jcrt/crc.py). Infeasible alpha: threshold 0, the whole brain is predicted.
  budget lowest threshold on s = max(p_ET, p_NETC) whose mean FP volume on the calibration patients is <= the
         budget (mL). Same threshold for NETC and ET. No FNR guarantee.
Metrics  class-wise voxel FNR (patients with the class) and FPR (all patients), FP volume, any-overlap and IoU >= 0.5
         lesion-wise sensitivity and lesion-wise Dice for all lesions and lesions < 5 mm (jcrt/lesions.py).

Phases (run in order, all with the same --out):
  export      GPU. Scores of every model on every pool patient, stored as float16 bits, and their histograms.
  thresholds  CPU. CRC and FP-budget thresholds for every model, operating point and split.
              --transfer-from <eval dir of the source cohort> adds split "direct": thresholds of the source cohort's
              calibration patients, evaluated on the whole pool.
  records     CPU. Lesion metrics per patient for every threshold it needs (the slow part; --workers).
  summary     CPU. per_split.csv, summary.csv (mean, sd, 2.5 and 97.5 percentiles over resplits), paired_diff.csv
              (J-CRT minus each other method, per split), calib_size.csv.

models.json:
  {"posthoc": {"head": "softmax", "ckpts": ["runs/baseline/best.pt"]},
   "jcrt":    {"head": "softmax", "ckpts": ["runs/jcrt_s0/best.pt", "runs/jcrt_s1/best.pt", "runs/jcrt_s2/best.pt"]},
   "indep":   {"head": "sigmoid", "ckpts": [{"NETC": "runs/indep_NETC_s0/best.pt", "SNFH": "...", "ET": "..."}, ...]}}
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from jcrt.crc import NBINS, RiskTable, histograms, to_bits
from jcrt.data import CHANNELS, CLASSES, load_case, load_split
from jcrt.lesions import CaseLesions

CLS = list(CLASSES)                 # NETC, SNFH, ET -> score channels 0, 1, 2
NETC, ET = 0, 2
ALPHAS = (0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30)
BUDGETS = (2, 5, 10, 50)
CALIB_SIZES = (5, 10, 15, 20, 25, 30)


def conditions(groups: dict) -> list[str]:
    return [f"{g}_{i}" for g, n in groups.items() for i in range(n)]


def info(out: Path) -> dict:
    return json.load(open(out / "pool.json"))


# ------------------------------------------------------------------ export
def load_models(spec: dict, in_ch: int, device):
    import torch
    from jcrt.model import UNet2D
    ld = lambda f: torch.load(f, map_location="cpu", weights_only=True)
    out = {}
    for g, s in spec.items():
        for i, ck in enumerate(s["ckpts"]):
            if s["head"] == "softmax":
                m = UNet2D(in_ch, 4); m.load_state_dict(ld(ck)); ms = {None: m.to(device).eval()}
            else:
                ms = {}
                for c in CLS:
                    m = UNet2D(in_ch, 1); m.load_state_dict(ld(ck[c])); ms[c] = m.to(device).eval()
            out[f"{g}_{i}"] = (s["head"], ms)
    return out


def export(a):
    import torch
    split = load_split(a.split)
    if a.pool == "all":
        pool = sorted(c for r in split.values() for c in r); nc = len(pool) // 2
    else:
        pool = split["calib"] + split["test"]; nc = len(split["calib"])
    spec = json.load(open(a.models))
    out = Path(a.out); (out / "common").mkdir(parents=True, exist_ok=True)
    groups = {g: len(s["ckpts"]) for g, s in spec.items()}
    json.dump({"pool": pool, "n_calib": nc, "groups": groups, "models": spec, "channels": a.channels},
              open(out / "pool.json", "w"), indent=1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ch = [CHANNELS.index(c) for c in a.channels]
    models = load_models(spec, len(ch), dev)
    pos = {c: np.zeros((len(pool), 3, NBINS), np.int64) for c in models}
    neg = {c: np.zeros_like(pos[c]) for c in models}
    for c in models:
        (out / "scores" / c).mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for i, cid in enumerate(pool):
            img, gt, z = load_case(a.data, cid)
            np.savez_compressed(out / "common" / f"{cid}.npz", gt=gt, brain=(img != 0).any(1), z=z)
            for c, (head, ms) in models.items():
                parts = []
                for s in range(0, len(img), 64):
                    x = torch.from_numpy(img[s:s + 64][:, ch].astype(np.float32)).to(dev)
                    if head == "softmax":
                        p = torch.softmax(ms[None](x).float(), 1)[:, 1:]
                    else:
                        p = torch.cat([torch.sigmoid(ms[k](x).float()) for k in CLS], 1)
                    parts.append(to_bits(p))
                bits = np.concatenate(parts)
                pos[c][i], neg[c][i] = histograms(bits, gt)
                np.save(out / "scores" / c / f"{cid}.npy", bits)
            print(f"export {i + 1}/{len(pool)} {cid}", flush=True)
    for c in models:
        np.savez_compressed(out / "scores" / f"hist_{c}.npz", pos=pos[c], neg=neg[c])


# ------------------------------------------------------------------ thresholds
def load_tables(out: Path) -> dict[str, RiskTable]:
    return {c: RiskTable(*(lambda d: (d["pos"], d["neg"]))(np.load(out / "scores" / f"hist_{c}.npz")))
            for c in conditions(info(out)["groups"])}


def resplits(n: int, nc: int, b: int) -> list[tuple]:
    rng = np.random.default_rng(0)
    perms = [rng.permutation(n) for _ in range(b)]
    return [("fixed", np.arange(nc), np.arange(nc, n))] + [(s, p[:nc], p[nc:]) for s, p in enumerate(perms)]


def fp_hist_one(job):
    out, cid, cond = job
    d = np.load(out / "common" / f"{cid}.npz")
    bits = np.load(out / "scores" / cond / f"{cid}.npy", mmap_mode="r")
    s = np.maximum(bits[:, ET], bits[:, NETC])
    neg = d["brain"] & (d["gt"] != 1) & (d["gt"] != 3)
    return cid, cond, np.bincount(s[neg], minlength=NBINS)[:NBINS]


def fp_hists(out: Path, workers: int) -> dict:
    f = out / "fp_hist.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    I = info(out); jobs = [(out, p, c) for p in I["pool"] for c in conditions(I["groups"])]
    H = {}
    with Pool(workers) as pool:
        for cid, c, h in pool.imap_unordered(fp_hist_one, jobs, chunksize=2):
            H[c, cid] = h
    H = {c: np.stack([H[c, p] for p in I["pool"]]) for c in conditions(I["groups"])}
    pickle.dump(H, open(f, "wb"))
    return H


def crc_bins(tab: RiskTable, ids, alpha: float) -> tuple[tuple, tuple]:
    b = [tab.threshold(ids, k, alpha) for k in range(3)]
    return tuple(0 if x is None else x for x in b), tuple(x is not None for x in b)


def budget_bin(fph: np.ndarray, ids, ml: float) -> int:
    tail = np.cumsum(fph[ids].mean(0)[::-1])[::-1] / 1e3    # mean FP volume (mL) at threshold bin b
    ok = np.nonzero(tail <= ml)[0]
    return int(ok.min()) if len(ok) else NBINS - 1


def thresholds(a):
    out = Path(a.out); I = info(out); N, nc = len(I["pool"]), I["n_calib"]
    conds = conditions(I["groups"]); T = load_tables(out); F = fp_hists(out, a.workers)
    splits = resplits(N, nc, a.n_splits)
    th, feas = {}, {}
    for c in conds:
        for s, cal, _ in splits:
            for al in a.alphas:
                th[c, "crc", al, s], feas[c, al, s] = crc_bins(T[c], cal, al)
            for ml in a.budgets:
                b = budget_bin(F[c], cal, ml); th[c, "budget", ml, s] = (b, b, b)
    if a.transfer_from:
        src = Path(a.transfer_from); SI = info(src); ST = load_tables(src); SF = fp_hists(src, a.workers)
        cal = np.arange(SI["n_calib"])
        if SI["groups"] != I["groups"]:
            raise ValueError("source and target evaluations must use the same models.json groups")
        for c in conds:
            for al in a.alphas:
                th[c, "crc", al, "direct"], feas[c, al, "direct"] = crc_bins(ST[c], cal, al)
            for ml in a.budgets:
                b = budget_bin(SF[c], cal, ml); th[c, "budget", ml, "direct"] = (b, b, b)
        splits.append(("direct", None, np.arange(N)))
    pickle.dump({"th": th, "feas": feas, "splits": splits, "alphas": list(a.alphas), "budgets": list(a.budgets)},
                open(out / "thresholds.pkl", "wb"))
    print("thresholds", len(th), flush=True)


# ------------------------------------------------------------------ records
def record_one(job):
    out, cid, keys = job
    f = out / "records" / f"{cid}.pkl"
    if f.exists():
        return cid, 0
    d = np.load(out / "common" / f"{cid}.npz"); z = d["z"]
    gt = np.zeros((155, 240, 240), np.uint8); brain = np.zeros(gt.shape, bool)
    gt[z], brain[z] = d["gt"], d["brain"]
    les = CaseLesions(gt, brain)
    row = np.full(155, -1); row[z] = np.arange(len(z))
    zsel = row[les.bb[0]]; zin = zsel >= 0
    res = {}
    for c in sorted({k[0] for k in keys}):
        S = np.load(out / "scores" / c / f"{cid}.npy", mmap_mode="r")
        e = np.asarray(S[:, ET])[(slice(None),) + les.bb[1:]][zsel[zin]]
        n = np.asarray(S[:, NETC])[(slice(None),) + les.bb[1:]][zsel[zin]]
        for _, bn, be in (k for k in keys if k[0] == c):
            pred = np.zeros(les.labels.shape, bool)
            pred[zin] = (e >= be) | (n >= bn)
            m = les.metrics(pred)
            res[c, bn, be] = (np.concatenate([m["n"], m["any"], m["iou5"], [m["fp_ml"]]]).astype(np.float32),
                              m["dice"].astype(np.float32))
    tmp = f.with_suffix(".tmp")
    pickle.dump({"bins": les.bins, "rec": res}, open(tmp, "wb")); os.replace(tmp, f)
    return cid, len(keys)


def records(a):
    out = Path(a.out); I = info(out); P = pickle.load(open(out / "thresholds.pkl", "rb"))
    need = {i: set() for i in range(len(I["pool"]))}
    ev = {s: e for s, _, e in P["splits"]}
    for (c, _, _, s), t in P["th"].items():
        for i in ev[s]:
            need[int(i)].add((c, t[NETC], t[ET]))
    (out / "records").mkdir(exist_ok=True)
    jobs = sorted(((out, I["pool"][i], sorted(k)) for i, k in need.items()), key=lambda j: -len(j[2]))
    with Pool(a.workers) as pool:
        for n, (cid, nk) in enumerate(pool.imap_unordered(record_one, jobs)):
            print(f"records {n + 1}/{len(jobs)} {cid} keys={nk} {time.strftime('%H:%M')}", flush=True)


# ------------------------------------------------------------------ summary
def lesion_summary(R: dict, keys: list) -> dict:
    """keys: (case id, record key) of the evaluated patients."""
    V = np.stack([R[p]["rec"][k][0] for p, k in keys])
    dice = np.concatenate([R[p]["rec"][k][1] for p, k in keys])
    bins = np.concatenate([R[p]["bins"] for p, _ in keys])
    n, hit, iou5 = V[:, 0:4].sum(0), V[:, 4:8].sum(0), V[:, 8:12].sum(0)
    q = lambda x, y: float(x / y) if y else np.nan
    small = bins == 0
    return {"sens_all": q(hit.sum(), n.sum()), "sens_<5": q(hit[0], n[0]),
            "iou5_all": q(iou5.sum(), n.sum()), "iou5_<5": q(iou5[0], n[0]),
            "dice_all": float(dice.mean()) if len(dice) else np.nan,
            "dice_<5": float(dice[small].mean()) if small.any() else np.nan,
            "fp_ml": float(V[:, 12].mean()), "n_lesions": float(n.sum()), "n_lesions_<5": float(n[0])}


def summary(a):
    out = Path(a.out); I = info(out); P = pickle.load(open(out / "thresholds.pkl", "rb"))
    pool, groups = I["pool"], I["groups"]; T = load_tables(out)
    R = {p: pickle.load(open(out / "records" / f"{p}.pkl", "rb")) for p in pool}
    ops = [("crc", x) for x in P["alphas"]] + [("budget", x) for x in P["budgets"]]
    npos = next(iter(T.values())).npos
    rows = []
    for s, _, ev in P["splits"]:
        evpos = [ev[npos[ev, k] > 0] for k in range(3)]
        for g, ns in groups.items():
            for kind, op in ops:
                per_seed = []
                for c in (f"{g}_{i}" for i in range(ns)):
                    t = P["th"][c, kind, op, s]
                    m = lesion_summary(R, [(pool[i], (c, t[NETC], t[ET])) for i in ev])
                    for k, name in enumerate(CLS):
                        f = T[c].fnr[evpos[k], k, t[k]]
                        m[f"fnr_{name}"] = float(f.mean()) if len(f) else np.nan
                        m[f"fpr_{name}"] = float(T[c].fpr[ev, k, t[k]].mean())
                        if kind == "crc":
                            m[f"pat_fnr_gt_alpha_{name}"] = float((f > op).mean()) if len(f) else np.nan
                            m[f"infeasible_{name}"] = float(not P["feas"][c, op, s][k])
                    per_seed.append(m)
                row = {"split": s, "group": g, "kind": kind, "op": op}
                row.update({k: float(np.nanmean([m[k] for m in per_seed])) for k in per_seed[0]})
                rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(out / "per_split.csv", index=False, float_format="%.6f")
    mets = [c for c in df.columns if c not in ("split", "group", "kind", "op")]
    rs = df[df.split.map(lambda x: isinstance(x, (int, np.integer)))]
    q = rs.groupby(["kind", "op", "group"])[mets]
    summ = pd.concat({"mean": q.mean(), "sd": q.std(), "p2.5": q.quantile(0.025), "p97.5": q.quantile(0.975)}, axis=1)
    summ.columns = [f"{m}|{st}" for st, m in summ.columns]
    summ.reset_index().to_csv(out / "summary.csv", index=False, float_format="%.6f")
    dif = []
    if "jcrt" in groups:
        for (kind, op), d in rs.groupby(["kind", "op"]):
            w = {g: x.set_index("split")[mets] for g, x in d.groupby("group")}
            for o in (g for g in groups if g != "jcrt"):
                z = w["jcrt"] - w[o]
                for m in mets:
                    v = z[m].dropna()
                    if len(v):
                        dif.append({"kind": kind, "op": op, "diff": f"jcrt-{o}", "metric": m, "mean": v.mean(),
                                    "p2.5": v.quantile(0.025), "p97.5": v.quantile(0.975), "frac_pos": (v > 0).mean()})
    pd.DataFrame(dif).to_csv(out / "paired_diff.csv", index=False, float_format="%.6f")
    calib_size(out, I, T, P)
    print("summary written to", out, flush=True)


def calib_size(out: Path, I: dict, T: dict, P: dict):
    """FNR and FPR when only the first m patients of each resplit's calibration half are used to calibrate."""
    nc = I["n_calib"]; rows = []
    perms = [(cal, ev) for s, cal, ev in P["splits"] if isinstance(s, (int, np.integer))]
    for al in (0.05, 0.10, 0.20):
        for k, name in enumerate(CLS):
            for m in sorted({x for x in CALIB_SIZES if x < nc} | {nc}):
                for g, ns in I["groups"].items():
                    z = []
                    for cal, ev in perms:
                        r = []
                        for c in (f"{g}_{i}" for i in range(ns)):
                            b = T[c].threshold(cal[:m], k, al); ok = b is not None; b = b or 0
                            p = ev[T[c].npos[ev, k] > 0]
                            r.append((T[c].fnr[p, k, b].mean() if len(p) else np.nan, T[c].fpr[ev, k, b].mean(), ok))
                        z.append(np.nanmean(r, 0))
                    z = np.array(z)
                    rows.append({"alpha": al, "cls": name, "n_calib": m, "group": g, "fnr_mean": z[:, 0].mean(),
                                 "frac_fnr_gt_alpha": (z[:, 0] > al).mean(), "fpr_mean": z[:, 1].mean(),
                                 "fpr_sd": z[:, 1].std(ddof=1), "infeasible": 1 - z[:, 2].mean()})
    pd.DataFrame(rows).to_csv(out / "calib_size.csv", index=False, float_format="%.6f")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("export", "thresholds", "records", "summary"))
    ap.add_argument("--out", required=True, help="evaluation directory")
    ap.add_argument("--data", help="export: directory of case files")
    ap.add_argument("--split", help="export: split json")
    ap.add_argument("--models", help="export: models.json")
    ap.add_argument("--channels", nargs="+", default=list(CHANNELS), choices=CHANNELS, help="export: input channels")
    ap.add_argument("--pool", choices=("calib+test", "all"), default="calib+test", help="export")
    ap.add_argument("--n-splits", type=int, default=1000, help="thresholds")
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS), help="thresholds")
    ap.add_argument("--budgets", type=float, nargs="+", default=list(BUDGETS), help="thresholds: FP budgets in mL")
    ap.add_argument("--transfer-from", help="thresholds: evaluation directory of the source cohort")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"export": export, "thresholds": thresholds, "records": records, "summary": summary}[a.phase](a)


if __name__ == "__main__":
    main()
