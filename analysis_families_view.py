#!/usr/bin/env python
"""(1) Referral of grade >= 5 per detector family with mean +- SD over seeds, and
(2) view-group (Mondrian) conformal thresholds: one threshold for occlusal and one for
non-occlusal (frontal + lateral) photographs, against a single marginal threshold.

    python analysis_families_view.py --results results --patients ~/icdas_patient_split/patients.csv --out results/extra
"""
import argparse, csv, glob, math, os, re
import numpy as np
from scipy.stats import beta

NAME = re.compile(r"^(?P<v>.+)_(?P<h>flat|ordinal)_(?P<l>hard|soft)_s(?P<s>\d+)$")
A = D = 0.1
GRADE, COL = 5, 2


def k_conf(n): return math.floor(A * (n + 1))


_P = {}
def k_pac(n):
    if n not in _P:
        ks = np.arange(1, n + 1); ok = beta.sf(A, ks, n - ks + 1) <= D
        _P[n] = int(ks[ok].max()) if ok.any() else 0
    return _P[n]


def lam(pos, k): return -np.inf if k < 1 else float(np.sort(pos)[k - 1])


def view_of(n):
    n = n.lower()
    return "frontal" if "frontal" in n else "lateral" if "lateral" in n else "occlusal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--patients", required=True)
    ap.add_argument("--out", default="results/extra"); ap.add_argument("--splits", type=int, default=500)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    stem = lambda s: os.path.splitext(os.path.basename(str(s)))[0]  # noqa: E731
    pmap = {stem(r["image"]): r["patient"] for r in csv.DictReader(open(a.patients))}
    runs = []
    for f in sorted(glob.glob(os.path.join(a.results, "*", "cache.npz"))):
        m = NAME.match(os.path.basename(os.path.dirname(f)))
        if m:
            runs.append((m, dict(np.load(f))))
    names = runs[0][1]["img_name"]
    pats = np.unique([pmap[stem(n)] for n in names]); pidx = {p: i for i, p in enumerate(pats)}
    rng = np.random.default_rng(0)
    splits = [np.isin(np.arange(len(pats)), rng.permutation(len(pats))[: len(pats) // 2]) for _ in range(a.splits)]

    fam_rows, view_rows = [], []
    for m, c in runs:
        assert (c["img_name"] == names).all()
        pid = np.array([pidx[pmap[stem(n)]] for n in c["img_name"]])
        s, y = c["img_score"][:, COL], c["img_maxgt"] >= GRADE
        fx = c["img_fixed"] >= GRADE
        vw = np.array([view_of(n) for n in c["img_name"]]); occ = vw == "occlusal"
        ps = np.array([s[pid == i].max() for i in range(len(pats))])
        py = np.array([y[pid == i].any() for i in range(len(pats))])
        R = {k: [] for k in ("fixed", "conf", "pac", "pconf", "ppac")}
        V = {k: {"tp": {v: 0 for v in ("frontal", "lateral", "occlusal")}, "n": {v: 0 for v in ("frontal", "lateral", "occlusal")},
                 "tn": 0, "nn": 0, "fail": [], "finite": []} for k in ("marginal", "mondrian")}
        for cal in splits:
            ci = cal[pid]; ev = ~ci
            pos = s[ci & y]
            for key, l in (("conf", lam(pos, k_conf(len(pos)))), ("pac", lam(pos, k_pac(len(pos))))):
                pr = s[ev] >= l; R[key].append((pr[y[ev]].mean(), (~pr[~y[ev]]).mean()))
            pr = fx[ev]; R["fixed"].append((pr[y[ev]].mean(), (~pr[~y[ev]]).mean()))
            pp = ps[cal & py]
            for key, l in (("pconf", lam(pp, k_conf(len(pp)))), ("ppac", lam(pp, k_pac(len(pp))))):
                pr = ps[~cal] >= l; R[key].append((pr[py[~cal]].mean(), (~pr[~py[~cal]]).mean()))
            # marginal vs view-group (occlusal / non-occlusal) conformal thresholds
            lm = lam(pos, k_conf(len(pos)))
            po, pn = s[ci & y & occ], s[ci & y & ~occ]
            lo, ln = lam(po, k_conf(len(po))), lam(pn, k_conf(len(pn)))
            thr = {"marginal": np.full(len(s), lm), "mondrian": np.where(occ, lo, ln)}
            for key, t in thr.items():
                pr = (s >= t) & ev
                for v in ("frontal", "lateral", "occlusal"):
                    sel = ev & y & (vw == v); V[key]["tp"][v] += int(pr[sel].sum()); V[key]["n"][v] += int(sel.sum())
                V[key]["tn"] += int((~pr[ev & ~y]).sum()); V[key]["nn"] += int((ev & ~y).sum())
                nsel = ev & y & ~occ
                if nsel.any():
                    V[key]["fail"].append(pr[nsel].mean() < 1 - A)
            V["mondrian"]["finite"].append(np.isfinite(ln))
        row = dict(variant=m["v"], head=m["h"], labels=m["l"], seed=int(m["s"]))
        for k, v in R.items():
            v = np.array(v, float)
            row[f"{k}_sens"], row[f"{k}_spec"], row[f"{k}_fail"] = np.nanmean(v[:, 0]), np.nanmean(v[:, 1]), np.nanmean(v[:, 0] < 1 - A)
        fam_rows.append(row)
        for key, d in V.items():
            r = dict(variant=m["v"], head=m["h"], labels=m["l"], seed=int(m["s"]), rule=key)
            for v in ("frontal", "lateral", "occlusal"):
                r[f"sens_{v}"] = d["tp"][v] / max(d["n"][v], 1)
            r["sens_all"] = sum(d["tp"].values()) / max(sum(d["n"].values()), 1)
            r["sens_nonocc"] = (d["tp"]["frontal"] + d["tp"]["lateral"]) / max(d["n"]["frontal"] + d["n"]["lateral"], 1)
            r["P(nonocc_sens<0.9)"] = float(np.mean(d["fail"])) if d["fail"] else np.nan
            r["spec"] = d["tn"] / max(d["nn"], 1)
            r["finite_nonocc_thr"] = float(np.mean(d["finite"])) if d["finite"] else np.nan
            view_rows.append(r)

    import pandas as pd
    f = pd.DataFrame(fam_rows); v = pd.DataFrame(view_rows)
    f.to_csv(os.path.join(a.out, "families_per_run.csv"), index=False)
    v.to_csv(os.path.join(a.out, "view_mondrian_per_run.csv"), index=False)
    g = ["variant", "head", "labels"]
    agg = f.drop(columns="seed").groupby(g).agg(["mean", "std"]).round(3)
    agg.to_csv(os.path.join(a.out, "families_mean_sd.csv"))
    vagg = v.drop(columns="seed").groupby(g + ["rule"]).mean().round(3)
    vagg.to_csv(os.path.join(a.out, "view_mondrian.csv"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(agg.to_string()); print(vagg.to_string())


if __name__ == "__main__":
    main()
