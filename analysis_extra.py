#!/usr/bin/env python
"""Reviewer-proofing analyses on the cached test-set outputs (CPU only, no retraining).

A. Calibration: raw vs post-hoc temperature scaling (T fitted on the calibration half of each
   patient-level split, evaluated on the other half). Answers "why not just temperature scaling?"
B. Referral thresholds at alpha: naive empirical quantile vs split-conformal vs PAC
   (training-conditional, confidence 1-delta) vs the fixed 0.25 rule. Reports mean sensitivity /
   specificity and how often the test-half sensitivity falls below 1-alpha.
C. Patient-level cluster bootstrap CIs for differences between configurations
   (ECE, QWK, MAE on matched lesions; seeds pooled).

    python analysis_extra.py --results results --patients ~/icdas_patient_split/patients.csv --out results/extra
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ordinal_icdas.conformal import ece, weighted_kappa  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
NAME = re.compile(r"^(?P<variant>.+)_(?P<head>flat|ordinal)_(?P<labels>hard|soft)_s(?P<seed>\d+)$")


def load(results, patients):
    stem = lambda s: os.path.splitext(os.path.basename(str(s)))[0]  # noqa: E731
    pmap = {stem(r["image"]): r["patient"] for r in csv.DictReader(open(patients))}
    runs = {}
    for d in sorted(glob.glob(os.path.join(results, "*", "cache.npz"))):
        name = os.path.basename(os.path.dirname(d))
        m = NAME.match(name)
        if not m:
            continue
        c = dict(np.load(d))
        c["patient"] = np.array([pmap[stem(n)] for n in c["img_name"]])
        P = c["les_p"].astype(np.float64)
        c["dist"] = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
        runs[name] = (m.groupdict(), c)
    return runs


# ---------------------------------------------------------------------------------- A. calibration
def temper(d, T):
    z = np.log(np.clip(d, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(d, y):
    return float(-np.mean(np.log(np.clip(d[np.arange(len(y)), y], 1e-12, 1))))


def brier(d, y):
    oh = np.zeros_like(d)
    oh[np.arange(len(y)), y] = 1
    return float(np.mean(((d - oh) ** 2).sum(1)))


def calib_metrics(d, y):
    yhat = d.argmax(1)
    return dict(ece=ece(d.max(1), (yhat == y).astype(float)), nll=nll(d, y), brier=brier(d, y))


def calibration(c, splits):
    from scipy.optimize import minimize_scalar

    d, y = c["dist"], c["les_gt"].astype(int)
    out = {"raw": [], "ts": [], "T": []}
    for cal_p in splits:
        cal = cal_p[c["lpid"]]
        r = minimize_scalar(lambda lt: nll(temper(d[cal], np.exp(lt)), y[cal]), bounds=(np.log(0.1), np.log(10)),
                            method="bounded", options={"xatol": 1e-3})
        T = float(np.exp(r.x))
        out["raw"].append(calib_metrics(d[~cal], y[~cal]))
        out["ts"].append(calib_metrics(temper(d[~cal], T), y[~cal]))
        out["T"].append(T)
    agg = {}
    for k in ("raw", "ts"):
        for mtr in ("ece", "nll", "brier"):
            agg[f"{k}_{mtr}"] = float(np.mean([r[mtr] for r in out[k]]))
    agg["T"] = float(np.median(out["T"]))
    return agg


# ---------------------------------------------------------------------------------- B. thresholds
def k_conformal(n, a):
    return math.floor(a * (n + 1))


_PAC = {}


def k_pac(n, a, delta):
    """largest k s.t. P(miss rate of the k-th smallest positive score > a) <= delta."""
    from scipy.stats import beta

    key = (n, a, delta)
    if key not in _PAC:
        ks = np.arange(1, n + 1)
        ok = beta.sf(a, ks, n - ks + 1) <= delta
        _PAC[key] = int(ks[ok].max()) if ok.any() else 0  # sf increases with k, so ok is a prefix
    return _PAC[key]


def thr_from_k(pos, k):
    return -np.inf if k < 1 else float(np.sort(pos)[k - 1])


def thresholds(c, splits, a, delta, ti, grade):
    s = c["img_score"][:, ti]
    lab = (c["img_maxgt"] >= grade).astype(int)
    fixed = (c["img_fixed"] >= grade).astype(int)
    res = {m: {"sens": [], "spec": []} for m in ("naive", "conformal", "pac", "fixed")}
    for cal_p in splits:
        cal = cal_p[c["pid"]]
        pos = s[cal & (lab == 1)]
        n = len(pos)
        lams = {
            "naive": float(np.quantile(pos, a, method="linear")) if n else -np.inf,
            "conformal": thr_from_k(pos, k_conformal(n, a)),
            "pac": thr_from_k(pos, k_pac(n, a, delta)),
        }
        tl, ts = lab[~cal], s[~cal]
        for m, lam in lams.items():
            pr = ts >= lam
            res[m]["sens"].append(pr[tl == 1].mean())
            res[m]["spec"].append((~pr[tl == 0]).mean())
        pr = fixed[~cal] == 1
        res["fixed"]["sens"].append(pr[tl == 1].mean())
        res["fixed"]["spec"].append((~pr[tl == 0]).mean())
    out = {}
    for m, v in res.items():
        se, sp = np.array(v["sens"]), np.array(v["spec"])
        out[m] = dict(sens=float(se.mean()), spec=float(sp.mean()), p_below=float((se < 1 - a).mean()),
                      sens_p05=float(np.percentile(se, 5)))
    return out


# ---------------------------------------------------------------------------------- C. bootstrap
def lesion_metrics(d, y, K=7):
    yhat = d.argmax(1)
    return dict(ece=ece(d.max(1), (yhat == y).astype(float)), qwk=weighted_kappa(y, yhat, K, "quadratic"),
                mae=float(np.abs(yhat - y).mean()), acc=float((yhat == y).mean()))


def bootstrap(runsA, runsB, B, rng):
    """runsX: list of caches (seeds). Cluster bootstrap over test patients; metric = mean over seeds."""
    pats = np.arange(int(runsA[0]["pid"].max()) + 1)
    def per_patient(cs):
        out = []
        for c in cs:
            order = np.argsort(c["lpid"], kind="stable")
            bounds = np.searchsorted(c["lpid"][order], np.r_[pats, len(pats)])
            out.append({p: order[bounds[p]:bounds[p + 1]] for p in pats})
        return out
    ia, ib = per_patient(runsA), per_patient(runsB)
    def metric(cs, idx, sample):
        vals = []
        for c, ix in zip(cs, idx):
            sel = np.concatenate([ix[p] for p in sample])
            vals.append(lesion_metrics(c["dist"][sel], c["les_gt"][sel].astype(int)))
        return {k: np.mean([v[k] for v in vals]) for k in vals[0]}
    point = {k: metric(runsB, ib, pats)[k] - metric(runsA, ia, pats)[k] for k in ("ece", "qwk", "mae", "acc")}
    diffs = {k: [] for k in point}
    for _ in range(B):
        smp = rng.choice(pats, len(pats), replace=True)
        mb, ma = metric(runsB, ib, smp), metric(runsA, ia, smp)
        for k in diffs:
            diffs[k].append(mb[k] - ma[k])
    return {k: dict(diff=float(point[k]), lo=float(np.percentile(diffs[k], 2.5)),
                    hi=float(np.percentile(diffs[k], 97.5))) for k in point}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--patients", required=True)
    ap.add_argument("--out", default="results/extra")
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = load(a.results, a.patients)
    rng = np.random.default_rng(a.seed)
    pats = np.unique(next(iter(runs.values()))[1]["patient"])
    pid = {p: i for i, p in enumerate(pats)}
    for _, c in runs.values():  # integer patient ids per image and per matched lesion
        c["pid"] = np.array([pid[p] for p in c["patient"]])
        c["lpid"] = c["pid"][c["les_img"].astype(int)]
    splits = []
    for _ in range(a.splits):
        m = np.zeros(len(pats), bool)
        m[rng.permutation(len(pats))[: len(pats) // 2]] = True
        splits.append(m)

    groups = {}
    for name, (meta, c) in runs.items():
        groups.setdefault((meta["variant"], meta["head"], meta["labels"]), []).append(c)

    # A + B
    rowsA, rowsB = [], []
    for key, cs in sorted(groups.items()):
        cal = [calibration(c, splits) for c in cs]
        rowsA.append([*key] + [f"{np.mean([x[k] for x in cal]):.3f} ± {np.std([x[k] for x in cal], ddof=1):.3f}"
                               for k in ("raw_ece", "ts_ece", "raw_nll", "ts_nll", "raw_brier", "ts_brier", "T")])
        for ti, g in ((1, 3), (2, 5)):
            th = [thresholds(c, splits, a.alpha, a.delta, ti, g) for c in cs]
            for m in ("fixed", "naive", "conformal", "pac"):
                rowsB.append([*key, f"grade>={g}", m] + [f"{np.mean([t[m][k] for t in th]):.3f}"
                                                        for k in ("sens", "sens_p05", "p_below", "spec")])
        print("done", key)

    with open(os.path.join(a.out, "calibration_ts.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "head", "labels", "ECE_raw", "ECE_TS", "NLL_raw", "NLL_TS", "Brier_raw", "Brier_TS", "T_median"])
        w.writerows(rowsA)
    with open(os.path.join(a.out, "thresholds.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "head", "labels", "target", "method", "sens_mean", "sens_p05",
                    f"P(sens<{1-a.alpha:.2f})", "spec_mean"])
        w.writerows(rowsB)

    # C
    rowsC = []
    for v in sorted({k[0] for k in groups}):
        base = groups[(v, "flat", "hard")]
        for h, l in (("flat", "soft"), ("ordinal", "hard"), ("ordinal", "soft")):
            r = bootstrap(base, groups[(v, h, l)], a.boot, rng)
            rowsC.append([v, f"{h}/{l} - flat/hard"] + [f"{r[k]['diff']:+.4f} [{r[k]['lo']:+.4f}, {r[k]['hi']:+.4f}]"
                                                         for k in ("ece", "qwk", "mae", "acc")])
            print("boot", v, h, l)
    with open(os.path.join(a.out, "bootstrap_diffs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "comparison", "dECE [95% CI]", "dQWK [95% CI]", "dMAE [95% CI]", "dAcc [95% CI]"])
        w.writerows(rowsC)
    print("written ->", a.out)


if __name__ == "__main__":
    main()
