from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#356a93"
GOLD = "#d4a238"
GRAY = "#9aa5b4"
Q75_VIEWS = 4094.0
CUTOFF = "2026-10-30"


def duration_bin(sec: float) -> str:
    if sec <= 30:
        return "<=30s"
    if sec <= 60:
        return "31-60s"
    if sec <= 180:
        return "1-3m"
    if sec <= 600:
        return "3-10m"
    if sec <= 1800:
        return "10-30m"
    if sec <= 3600:
        return "30-60m"
    return ">60m"


def main():
    plt.rcParams.update({
        "font.size": 9.5,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df = pd.read_csv("prepared/train.csv.gz")
    df = df[df["has_thumbnail"] == True].copy()
    df["hot"] = (df["views"] > Q75_VIEWS).astype(int)

    mature = df[df["publish_date"] < CUTOFF].copy()
    recent = df[df["publish_date"] >= CUTOFF].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1))

    # Left: Count by publication year (+ <28d excluded), stacked Hot / Not hot
    y_grp = mature.groupby("year").agg(total=("hot", "size"), hot=("hot", "sum")).sort_index()
    labels_l = [f"'{str(y)[2:]}" for y in y_grp.index] + ["<28d\n(excl.)"]
    tot_l = list(y_grp["total"].values) + [len(recent)]
    hot_l = list(y_grp["hot"].values) + [int(recent["hot"].sum())]
    not_l = [t - h for t, h in zip(tot_l, hot_l)]

    x_l = np.arange(len(labels_l))
    cols_not_l = [BLUE] * len(y_grp) + [GRAY]
    axes[0].bar(x_l, hot_l, color=GOLD, width=0.64, label="Hot (views > 4,094)")
    axes[0].bar(x_l, not_l, bottom=hot_l, color=cols_not_l, width=0.64, label="Not hot")
    axes[0].set_xticks(x_l, labels=labels_l)
    axes[0].set_ylim(0, max(tot_l) * 1.18)
    axes[0].set_ylabel("Training videos")
    axes[0].set_xlabel("Publication year (and excluded <28d cohort)")
    axes[0].set_title("A. Publication year coverage (with hot share)", fontsize=10.5, fontweight="bold", pad=8)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[0].grid(axis="y", alpha=0.2)

    for xi, t, h in zip(x_l, tot_l, hot_l):
        pct = 100.0 * h / t if t > 0 else 0.0
        axes[0].text(xi, t + 18, f"{t:,}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=7.6)

    # Right: Count by duration bucket, stacked Hot / Not hot
    order = ["<=30s", "31-60s", "1-3m", "3-10m", "10-30m", "30-60m", ">60m"]
    mature["dbin"] = mature["duration_seconds"].map(duration_bin)
    d_grp = mature.groupby("dbin").agg(total=("hot", "size"), hot=("hot", "sum")).reindex(order)

    x_r = np.arange(len(order))
    tot_r = d_grp["total"].values
    hot_r = d_grp["hot"].values
    not_r = tot_r - hot_r

    axes[1].bar(x_r, hot_r, color=GOLD, width=0.60, label="Hot (views > 4,094)")
    axes[1].bar(x_r, not_r, bottom=hot_r, color=BLUE, width=0.60, label="Not hot")
    axes[1].set_xticks(x_r, labels=order, rotation=20)
    axes[1].set_ylim(0, max(tot_r) * 1.18)
    axes[1].set_ylabel("Training videos")
    axes[1].set_xlabel("Video duration bucket")
    axes[1].set_title("B. Duration coverage (with hot share)", fontsize=10.5, fontweight="bold", pad=8)
    axes[1].grid(axis="y", alpha=0.2)

    for xi, t, h in zip(x_r, tot_r, hot_r):
        pct = 100.0 * h / t if t > 0 else 0.0
        axes[1].text(xi, t + 28, f"{int(t):,}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=8.0)

    out_path = Path("plots/08_youtube_eda_clean.png")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()