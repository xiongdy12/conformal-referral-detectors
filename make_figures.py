#!/usr/bin/env python
"""Figures 2-4 of the manuscript from cached outputs. Usage: python make_figures.py RESULTS PATIENTS OUTDIR"""
import csv, glob, importlib.util, json, math, os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("cf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ordinal_icdas", "conformal.py"))
cf = importlib.util.module_from_spec(spec); spec.loader.exec_module(cf)

RES, PAT, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # validated categorical slots 1-4
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42})
stem = lambda s: os.path.splitext(os.path.basename(str(s)))[0]
pmap = {stem(r["image"]): r["patient"] for r in csv.DictReader(open(PAT))}
G = ["D0", "D1", "D2", "D3", "D4", "D5", "D6"]

def caches(cfg):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, f"{cfg}_s?", "cache.npz"))):
        c = dict(np.load(f)); pats = np.unique([pmap[stem(n)] for n in c["img_name"]])
        c["pid"] = np.array([np.searchsorted(pats, pmap[stem(n)]) for n in c["img_name"]]); c["npat"] = len(pats)
        P = c["les_p"].astype(float); c["d"] = P / P.sum(1, keepdims=True); out.append(c)
    return out

rng = np.random.default_rng(0)
def splits(n, R):
    return [np.isin(np.arange(n), rng.permutation(n)[: n // 2]) for _ in range(R)]

# ---------------- Fig 2: per-grade coverage and size of lesion-level sets (alpha = 0.1) ----------------
def grade_stats(cfg, method, R=200):
    cov, size = [], []
    for c in caches(cfg):
        y = c["les_gt"].astype(int); lp = c["pid"][c["les_img"].astype(int)]; S = cf.all_scores(c["d"], "lac" if method == "lac_cc" else "ordinal")
        for m in splits(c["npat"], R):
            cal = m[lp]; q = cf.calibrate_sets(S[cal], y[cal], 0.1, method, 7); st = cf.predict_sets(S[~cal], q); yt = y[~cal]
            cov.append([st[np.arange(len(yt)), yt][yt == g].mean() for g in range(7)])
            size.append([st.sum(1)[yt == g].mean() for g in range(7)])
    return np.nanmean(cov, 0), np.nanmean(size, 0)

fh_cov, fh_size = grade_stats("effb0_flat_hard", "ordinal")
os_cov, os_size = grade_stats("effb0_ordinal_soft", "ordinal")
cc_cov, cc_size = grade_stats("effb0_ordinal_soft", "lac_cc")
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
x = np.arange(7); w = 0.26
for i, (v, col, lab) in enumerate([(fh_cov, C1, "Marginal, flat head + hard labels"), (os_cov, C2, "Marginal, ordinal head + soft labels"),
                                   (cc_cov, C3, "Grade-conditional (Mondrian)")]):
    ax[0].bar(x + (i - 1) * w, v, w * 0.9, color=col, label=lab)
ax[0].axhline(0.9, color=INK, lw=0.8, ls="--"); ax[0].text(-0.45, 0.905, "target 0.90", ha="left", va="bottom", color=INK, fontsize=7)
ax[0].set_ylim(0.6, 1.0); ax[0].set_xticks(x, G); ax[0].set_ylabel("Coverage of true grade"); ax[0].set_title("(a) Coverage by true grade", loc="left", fontsize=8)
for i, (v, col) in enumerate([(fh_size, C1), (os_size, C2), (cc_size, C3)]):
    ax[1].bar(x + (i - 1) * w, v, w * 0.9, color=col)
ax[1].set_ylim(0, 3.5); ax[1].set_xticks(x, G); ax[1].set_ylabel("Mean set size (grades)"); ax[1].set_title("(b) Set size by true grade", loc="left", fontsize=8)
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=7)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(OUT, "fig2_grade_sets.pdf")); fig.savefig(os.path.join(OUT, "fig2_grade_sets.png"), dpi=200)
json.dump({"flat_hard_cov": fh_cov.tolist(), "ord_soft_cov": os_cov.tolist(), "cc_cov": cc_cov.tolist(),
           "flat_hard_size": fh_size.tolist(), "ord_soft_size": os_size.tolist(), "cc_size": cc_size.tolist()}, open(os.path.join(OUT, "fig2_data.json"), "w"), indent=1)

# ---------------- Fig 3: sensitivity across 500 splits, image and patient level (>= D5, alpha = 0.1) ----------------
A, D = 0.1, 0.1
def kpac(n):
    ks = np.arange(1, n + 1); ok = beta.sf(A, ks, n - ks + 1) <= D
    return int(ks[ok].max()) if ok.any() else 0
def lam(pos, k): return -np.inf if k < 1 else np.sort(pos)[k - 1]
def triage(cfg, level, R=500):
    res = {m: {"se": [], "sp": []} for m in ("Fixed 0.25", "Naive quantile", "Conformal", "PAC (δ=0.1)")}
    for c in caches(cfg):
        s, lab, fx, grp = c["img_score"][:, 2], c["img_maxgt"] >= 5, c["img_fixed"] >= 5, c["pid"]
        if level == "patient":
            n = c["npat"]; s2 = np.zeros(n); np.maximum.at(s2, grp, s); l2 = np.zeros(n, bool); np.logical_or.at(l2, grp, lab)
            f2 = np.zeros(n, bool); np.logical_or.at(f2, grp, fx); s, lab, fx, grp = s2, l2, f2, np.arange(n)
        for m in splits(c["npat"], R):
            cal = m[grp]; pos = s[cal & lab]; n = len(pos)
            L = {"Naive quantile": np.quantile(pos, A), "Conformal": lam(pos, math.floor(A * (n + 1))), "PAC (δ=0.1)": lam(pos, kpac(n))}
            t = ~cal
            for k, l in L.items():
                pr = s[t] >= l; res[k]["se"].append(pr[lab[t]].mean()); res[k]["sp"].append((~pr[~lab[t]]).mean())
            pr = fx[t]; res["Fixed 0.25"]["se"].append(pr[lab[t]].mean()); res["Fixed 0.25"]["sp"].append((~pr[~lab[t]]).mean())
    return res
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
summary = {}
for a_, level, title in ((ax[0], "image", "(a) Image-level referral"), (ax[1], "patient", "(b) Patient-level referral")):
    r = triage("effb0_ordinal_soft", level); names = list(r)
    data = [np.array(r[k]["se"]) for k in names]
    bp = a_.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1))
    for p, col in zip(bp["boxes"], (C1, C2, C3, C4)): p.set_facecolor(col); p.set_edgecolor(col); p.set_alpha(0.85)
    for wsk in bp["whiskers"] + bp["caps"]: wsk.set_color(MUTED)
    a_.axhline(0.9, color=INK, lw=0.8, ls="--")
    a_.set_xticks(range(1, 5), [n.replace(" ", "\n", 1) for n in names], fontsize=7)
    for i, k in enumerate(names):
        se, sp = np.array(r[k]["se"]), np.array(r[k]["sp"])
        a_.text(i + 1, 0.315, f"<0.90: {100*(se<0.9).mean():.0f}%\nspec {np.nanmean(sp):.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        summary[f"{level}:{k}"] = dict(sens=float(se.mean()), below=float((se < 0.9).mean()), spec=float(np.nanmean(sp)))
    a_.set_ylim(0.3, 1.02); a_.set_title(title, loc="left", fontsize=8)
ax[0].set_ylabel("Test-half sensitivity (≥D5)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_triage.pdf")); fig.savefig(os.path.join(OUT, "fig3_triage.png"), dpi=200)
json.dump(summary, open(os.path.join(OUT, "fig3_data.json"), "w"), indent=1)

# ---------------- Fig 4: sensitivity by view (marginal conformal threshold, image level) ----------------
rows = [r for r in csv.DictReader(open(os.path.join(RES, "extra", "per_view.csv")))
        if r["variant"] == "effb0" and r["head"] == "ordinal" and r["labels"] == "soft" and r["calibration"] == "marg"]
views = [r["view"].capitalize() for r in rows]; sens = [float(r["referral_sens(>=D5)"]) for r in rows]
c0 = caches("effb0_ordinal_soft")[0]
vn = [sum(1 for n, g in zip(c0["img_name"], c0["img_maxgt"]) if g >= 5 and r["view"] in n.lower().replace("mandibular", "occlusal").replace("maxillary", "occlusal")) for r in rows]
pat = summary["patient:Conformal"]["sens"]
fig, ax = plt.subplots(figsize=(3.4, 2.5))
b = ax.bar(range(3), sens, 0.6, color=C1); b2 = ax.bar([3.3], [pat], 0.6, color=C2)
ax.axhline(0.9, color=INK, lw=0.8, ls="--")
for i, (v, n) in enumerate(zip(sens, vn)): ax.text(i, v + 0.02, f"{v:.2f}\n(n={n})", ha="center", va="bottom", fontsize=7, color=INK)
ax.text(3.3, pat + 0.02, f"{pat:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks([0, 1, 2, 3.3], views + ["Patient\n(all views)"]); ax.set_ylim(0, 1.15); ax.set_ylabel("Sensitivity (≥D5), α = 0.1")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_views.pdf")); fig.savefig(os.path.join(OUT, "fig4_views.png"), dpi=200)
print(json.dumps(summary, indent=1)); print("views", list(zip(views, sens, vn)))
