"""Regenerate Figure 11 (training dynamics) from a new run."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
C1, C2 = "#2a78d6", "#eb6834"


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def panel(df, cols, labels, ylabel, path, best_epoch):
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)
    for c, lab, col in zip(cols, labels, (C1, C2)):
        ax.plot(df["epoch"], df[c], color=col, linewidth=1.6, label=lab)
    ax.axvline(best_epoch, color=MUTED, linestyle="--", linewidth=1)
    ax.text(best_epoch, ax.get_ylim()[1], " best", color=MUTED, va="top", fontsize=8)
    style(ax, "Epoch", ylabel)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ordinal/effb0_ordinal_soft_s0")
    ap.add_argument("--out", default="fig11")
    a = ap.parse_args()
    df = pd.read_csv(Path(a.run) / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m5095 = "metrics/mAP50-95(B)"
    fit = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df[m5095]
    best = int(df.loc[fit.idxmax(), "epoch"])

    panel(df, ["train/box_loss", "val/box_loss"], ["Training", "Validation"], "Box loss",
          out / "Figure 11a Training vs Validation Box Loss.png", best)
    panel(df, ["metrics/mAP50(B)", m5095], ["mAP@0.5", "mAP@0.5:0.95"], "Validation mAP",
          out / "Figure 11b map0.5.png", best)
    panel(df, ["metrics/precision(B)", "metrics/recall(B)"], ["Precision", "Recall"], "Validation score",
          out / "Figure 11c Precision dan Recall.png", best)

    r = df.loc[df["epoch"] == best].iloc[0]
    print(f"epochs run           : {int(df['epoch'].max())}")
    print(f"best epoch           : {best}")
    print(f"val mAP50 / mAP50-95 : {r['metrics/mAP50(B)']:.3f} / {r[m5095]:.3f}")
    print(f"val P / R            : {r['metrics/precision(B)']:.3f} / {r['metrics/recall(B)']:.3f}")
    gap = (df["val/box_loss"] - df["train/box_loss"])
    print(f"val - train box loss : first {gap.iloc[0]:.3f}, last {gap.iloc[-1]:.3f}")


if __name__ == "__main__":
    main()
