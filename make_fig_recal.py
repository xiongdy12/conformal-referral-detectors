import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
COL = {"conformal": "#2a78d6", "pac": "#eb6834"}
LAB = {"conformal": "Conformal", "pac": "PAC"}
src = pd.read_csv("results/extra/calsize.csv")
src = src[(src.level == "image") & (src.variant == "effb0") & (src["head"] == "ordinal") & (src.labels == "soft")]
ext = pd.read_csv("results/extra/external_recal.csv")
ext = ext[(ext.target == "cavity") & (ext.variant == "effb0") & (ext["head"] == "ordinal") & (ext.labels == "soft")]
ext = ext.groupby(["n_pos_cal", "method"], as_index=False)[["sens", "spec"]].mean()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), dpi=300)
for ax, metric, title in zip(axes, ["sens", "spec"], ["(a) Sensitivity", "(b) Specificity"]):
    for meth in ("conformal", "pac"):
        minN = 9 if meth == "conformal" else 22
        for df, ls, mk, where in ((src, "-", "o", "Source test set"), (ext, "--", "s", "DentalAI")):
            d = df[(df.method == meth) & (df.n_pos_cal >= minN)].sort_values("n_pos_cal")
            ax.plot(d.n_pos_cal, d[metric], ls=ls, marker=mk, ms=3.5, lw=1.6, color=COL[meth],
                    label=f"{LAB[meth]}, {where}")
    if metric == "sens":
        ax.axhline(0.9, color=MUTED, ls=":", lw=1); ax.text(205, 0.902, "target 0.90", color=MUTED, fontsize=7, ha="right", va="bottom")
        ax.set_ylim(0.85, 1.0)
    else:
        ax.set_ylim(0, 1.0)
    ax.set_xscale("log"); ax.set_xticks([9, 22, 50, 100, 200]); ax.set_xticklabels(["9", "22", "50", "100", "200"])
    ax.set_xlabel("Positive cases used for calibration", color=INK, fontsize=8)
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("figs/Fig10.png"); fig.savefig("figs/Fig10.pdf")
print("ok")
