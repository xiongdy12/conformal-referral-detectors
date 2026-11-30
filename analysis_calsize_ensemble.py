"""Two follow-up analyses on the cached test outputs (no retraining).

A. Calibration-set size: how many positive calibration cases are needed before the
   conformal / PAC referral threshold is finite and keeps its sensitivity guarantee?
B. Seed ensemble: does averaging the three seeds' referral scores (a common
   uncertainty baseline) give the guarantee by itself, and does it improve the
   specificity that conformal / PAC thresholds leave?

Usage:
    python analysis_calsize_ensemble.py results ~/icdas_patient_split/patients.csv results/extra
"""
import csv, glob, math, os, re, sys, warnings
import numpy as np
from scipy.stats import beta

warnings.filterwarnings("ignore")
NAME = re.compile(r"^(?P<v>.+)_(?P<h>flat|ordinal)_(?P<l>hard|soft)_s(?P<s>\d+)$")
stem = lambda s: os.path.splitext(os.path.basename(str(s)))[0]
A, D, R = 0.1, 0.1, 500
COL, GRADE = 2, 5                      # img_score column for P(grade >= 5)


def k_conf(n, a=A):
    return math.floor(a * (n + 1))


def k_pac(n, a=A, d=D):
    ks = np.arange(1, n + 1)
    ok = beta.sf(a, ks, n - ks + 1) <= d
    return int(ks[ok].max()) if ok.any() else 0


def lam(pos, k):
    return -np.inf if k < 1 else np.sort(pos)[k - 1]


def thresholds(pos):
    n = len(pos)
    return {"naive": np.quantile(pos, A) if n else -np.inf,
            "conformal": lam(pos, k_conf(n)), "pac": lam(pos, k_pac(n))}


def auroc(s, y):
    s, y = np.asarray(s), np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1 = y.sum(); n0 = (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(results, patients):
    pmap = {stem(r["image"]): r["patient"] for r in csv.DictReader(open(patients))}
    G = {}
    for f in sorted(glob.glob(os.path.join(results, "*", "cache.npz"))):
        m = NAME.match(os.path.basename(os.path.dirname(f)))
        if m:
            G.setdefault((m["v"], m["h"], m["l"]), []).append(dict(np.load(f)))
    first = next(iter(G.values()))[0]
    pats = np.unique([pmap[stem(n)] for n in first["img_name"]])
    ip = np.array([np.searchsorted(pats, pmap[stem(n)]) for n in first["img_name"]])
    for cs in G.values():
        for c in cs:
            assert (c["img_name"] == first["img_name"]).all()
    return G, pats, ip


def units(c, ip, P, level):
    """Return per-unit score, label, fixed-rule decision and unit->patient map."""
    s_img = c["img_score"][:, COL]
    y_img = c["img_maxgt"] >= GRADE
    f_img = c["img_fixed"] >= GRADE
    if level == "image":
        return s_img, y_img, f_img, ip
    s = np.zeros(P); np.maximum.at(s, ip, s_img)
    y = np.zeros(P, bool); np.logical_or.at(y, ip, y_img)
    f = np.zeros(P, bool); np.logical_or.at(f, ip, f_img)
    return s, y, f, np.arange(P)


# ---------------------------------------------------------------- A. size
def calsize(G, ip, P, rng, level, grid):
    rows = []
    for key, cs in sorted(G.items()):
        for m in grid:
            acc = {k: {"se": [], "sp": [], "inf": []} for k in ("naive", "conformal", "pac")}
            for c in cs:
                s, y, _, pat = units(c, ip, P, level)
                for _ in range(R):
                    # draw calibration PATIENTS until they hold m positive units
                    order = rng.permutation(P)
                    pos_per_pat = np.bincount(pat[y], minlength=P)
                    cum = np.cumsum(pos_per_pat[order])
                    if cum[-1] < m + 5:
                        break
                    cal_p = order[: np.searchsorted(cum, m) + 1]
                    cal = np.isin(pat, cal_p)
                    cp = s[cal & y]
                    pos = rng.choice(cp, size=m, replace=False)
                    ev = ~cal
                    for k, l in thresholds(pos).items():
                        pr = s[ev] >= l
                        acc[k]["se"].append(pr[y[ev]].mean())
                        acc[k]["sp"].append((~pr[~y[ev]]).mean())
                        acc[k]["inf"].append(np.isinf(l))
            for k, v in acc.items():
                se = np.array(v["se"])
                if len(se) == 0:
                    continue
                rows.append([level, *key, m, k, f"{se.mean():.3f}", f"{(se < 1 - A).mean():.3f}",
                             f"{np.mean(v['sp']):.3f}", f"{np.mean(v['inf']):.3f}"])
    return rows


# ---------------------------------------------------------------- B. ensemble
def ensemble(G, ip, P, rng, level):
    splits = [rng.permutation(P)[: P // 2] for _ in range(R)]
    rows = []
    for key, cs in sorted(G.items()):
        variants = {f"seed{i}": [c] for i, c in enumerate(cs)}
        variants["ensemble"] = cs
        for name, members in variants.items():
            U = [units(c, ip, P, level) for c in members]
            s = np.mean([u[0] for u in U], axis=0)
            y, pat = U[0][1], U[0][3]
            fixed = U[0][2] if len(members) == 1 else None
            acc = {k: {"se": [], "sp": []} for k in ("p>=0.5", "fixed", "conformal", "pac")}
            for sp in splits:
                cal = np.isin(pat, sp)
                L = thresholds(s[cal & y])
                ev = ~cal
                for k in ("conformal", "pac"):
                    pr = s[ev] >= L[k]
                    acc[k]["se"].append(pr[y[ev]].mean()); acc[k]["sp"].append((~pr[~y[ev]]).mean())
                pr = s[ev] >= 0.5
                acc["p>=0.5"]["se"].append(pr[y[ev]].mean()); acc["p>=0.5"]["sp"].append((~pr[~y[ev]]).mean())
                if fixed is not None:
                    pr = fixed[ev]
                    acc["fixed"]["se"].append(pr[y[ev]].mean()); acc["fixed"]["sp"].append((~pr[~y[ev]]).mean())
            au = auroc(s, y)
            for k, v in acc.items():
                if not v["se"]:
                    continue
                se = np.array(v["se"])
                rows.append([level, *key, name, k, f"{au:.3f}", f"{se.mean():.3f}",
                             f"{(se < 1 - A).mean():.3f}", f"{np.mean(v['sp']):.3f}"])
    return rows


def main():
    results, patients, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    G, pats, ip = load(results, patients)
    P = len(pats)
    print("patients", P, "| min positives for a finite threshold: conformal",
          next(n for n in range(1, 200) if k_conf(n) >= 1), "PAC",
          next(n for n in range(1, 200) if k_pac(n) >= 1))
    rng = np.random.default_rng(0)
    rows = calsize(G, ip, P, rng, "image", [5, 9, 10, 15, 20, 22, 25, 30, 40, 50, 60]) + \
           calsize(G, ip, P, rng, "patient", [5, 9, 10, 15, 20, 22, 25, 30, 35, 40])
    with open(os.path.join(out, "calsize.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["level", "variant", "head", "labels", "n_pos_cal", "method", "sens",
                     "P(sens<0.9)", "spec", "P(refer_all)"])
        w.writerows(rows)
    rng = np.random.default_rng(1)
    rows = ensemble(G, ip, P, rng, "image") + ensemble(G, ip, P, rng, "patient")
    with open(os.path.join(out, "ensemble.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["level", "variant", "head", "labels", "model", "rule", "AUROC", "sens",
                     "P(sens<0.9)", "spec"])
        w.writerows(rows)
    print("wrote calsize.csv and ensemble.csv to", out)


if __name__ == "__main__":
    main()
