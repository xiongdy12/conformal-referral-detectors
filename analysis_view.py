#!/usr/bin/env python
"""Conditional validity per intraoral view (frontal / lateral / occlusal), from cached outputs.

For each configuration (seeds pooled) and 500 patient-level calibration/test splits:
  * lesion-level ordinal prediction sets at alpha: coverage and size per view, with
    (i) one marginal threshold and (ii) view-conditional (Mondrian) thresholds;
  * image-level referral (grade >= 5) at alpha: sensitivity / specificity per view with a marginal
    conformal threshold and with view-conditional thresholds.

    python analysis_view.py --results results --patients ~/icdas_patient_split/patients.csv --out results/extra
"""

import argparse
import csv
import glob
import math
import os
import re
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ordinal_icdas.conformal import all_scores, conformal_quantile  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
NAME = re.compile(r"^(?P<variant>.+)_(?P<head>flat|ordinal)_(?P<labels>hard|soft)_s(?P<seed>\d+)$")
VIEWS = ("frontal", "lateral", "occlusal")


def view_of(name):
    n = name.lower()
    if "frontal" in n:
        return "frontal"
    if "lateral" in n:
        return "lateral"
    if "mandibular" in n or "maxillary" in n or "occlusal" in n:
        return "occlusal"
    return "other"


def sens_threshold(pos, a):
    k = math.floor(a * (len(pos) + 1))
    return -np.inf if k < 1 else float(np.sort(pos)[k - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--patients", required=True)
    ap.add_argument("--out", default="results/extra")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--grade", type=int, default=5, help="referral threshold grade (score column 2 = >=5)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stem = lambda s: os.path.splitext(os.path.basename(str(s)))[0]  # noqa: E731
    pmap = {stem(r["image"]): r["patient"] for r in csv.DictReader(open(a.patients))}
    col = {1: 0, 3: 1, 5: 2}[a.grade]

    groups = {}
    for f in sorted(glob.glob(os.path.join(a.results, "*", "cache.npz"))):
        m = NAME.match(os.path.basename(os.path.dirname(f)))
        if m:
            groups.setdefault((m["variant"], m["head"], m["labels"]), []).append(dict(np.load(f)))

    first = next(iter(groups.values()))[0]
    pats = np.unique([pmap[stem(n)] for n in first["img_name"]])
    pid = {p: i for i, p in enumerate(pats)}
    rng = np.random.default_rng(a.seed)
    splits = []
    for _ in range(a.splits):
        mk = np.zeros(len(pats), bool)
        mk[rng.permutation(len(pats))[: len(pats) // 2]] = True
        splits.append(mk)

    # descriptive counts (test split)
    iv = np.array([view_of(n) for n in first["img_name"]])
    lab = first["img_maxgt"] >= a.grade
    counts = {v: (int((iv == v).sum()), int(((iv == v) & lab).sum())) for v in VIEWS}

    rows = []
    for key, cs in sorted(groups.items()):
        acc = {f"{mode}_{v}_{m}": [] for mode in ("marg", "cond") for v in VIEWS
               for m in ("cov", "size", "sens", "spec")}
        for c in cs:
            ip = np.array([pid[pmap[stem(n)]] for n in c["img_name"]])
            iview = np.array([view_of(n) for n in c["img_name"]])
            li = c["les_img"].astype(int)
            lp, lv, y = ip[li], iview[li], c["les_gt"].astype(int)
            P = c["les_p"].astype(float)
            S = all_scores(P / np.clip(P.sum(1, keepdims=True), 1e-12, None), "ordinal")
            s_true = S[np.arange(len(y)), y]
            score, labi, = c["img_score"][:, col], (c["img_maxgt"] >= a.grade)
            for mk in splits:
                cal_l, cal_i = mk[lp], mk[ip]
                q_m = conformal_quantile(s_true[cal_l], a.alpha)
                lam_m = sens_threshold(score[cal_i & labi], a.alpha)
                for v in VIEWS:
                    tl, ti = (~cal_l) & (lv == v), (~cal_i) & (iview == v)
                    q_c = conformal_quantile(s_true[cal_l & (lv == v)], a.alpha)
                    lam_c = sens_threshold(score[cal_i & labi & (iview == v)], a.alpha)
                    for mode, q, lam in (("marg", q_m, lam_m), ("cond", q_c, lam_c)):
                        sets = S[tl] <= q
                        acc[f"{mode}_{v}_cov"].append(sets[np.arange(tl.sum()), y[tl]].mean())
                        acc[f"{mode}_{v}_size"].append(sets.sum(1).mean())
                        pr = score[ti] >= lam
                        acc[f"{mode}_{v}_sens"].append(pr[labi[ti]].mean() if labi[ti].any() else np.nan)
                        acc[f"{mode}_{v}_spec"].append((~pr[~labi[ti]]).mean() if (~labi[ti]).any() else np.nan)
        for mode in ("marg", "cond"):
            for v in VIEWS:
                rows.append([*key, mode, v] + [f"{np.nanmean(acc[f'{mode}_{v}_{m}']):.3f}"
                                               for m in ("cov", "size", "sens", "spec")])
        print("done", key)

    out = os.path.join(a.out, "per_view.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "head", "labels", "calibration", "view", "set_coverage", "set_size",
                    f"referral_sens(>=D{a.grade})", "referral_spec"])
        w.writerows(rows)
    print("test images per view (all, with >=D%d):" % a.grade, counts)
    print("written ->", out)


if __name__ == "__main__":
    main()
