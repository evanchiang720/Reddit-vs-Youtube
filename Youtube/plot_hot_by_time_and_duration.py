from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

NAVY = "#1c355e"
BLUE = "#356a93"
TEAL = "#63a097"
GOLD = "#b8860b"
ORANGE = "#bc633a"
GRAY = "#999999"
Q75_VIEWS = 4094.0
CUTOFF = "2026-10-30"


def setup_style():
    plt.rcParams.update({
        "font.size": 10,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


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


def plot_publish_time(mature: pd.DataFrame, recent: pd.DataFrame, out_dir: Path):
    y_grp = mature.groupby("year").agg(
        n=("views", "size"),
        hot_pct=("hot", lambda s: 100.0 * s.mean()),
        med_views=("views", "median"),
    ).sort_index()

    m26 = mature[mature["year"] == 2026].copy()
    m26["ym"] = m26["publish_date"].str.slice(0, 7)
    m26_grp = m26.groupby("ym").agg(
        n=("views", "size"),
        hot_pct=("hot", lambda s: 100.0 * s.mean()),
        med_views=("views", "median"),
    ).sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: By year
    x_y = np.arange(len(y_grp))
    bars_y = axes[0].bar(x_y, y_grp["hot_pct"].values, color=BLUE, width=0.65)
    axes[0].axhline(25.0, color=GOLD, linestyle="--", linewidth=1.2, label="Overall train hot share (~25%)")
    axes[0].set_xticks(x_y, labels=y_grp.index.astype(str), rotation=35)
    axes[0].set_ylim(0, max(55.0, float(y_grp["hot_pct"].max()) + 12.0))
    axes[0].set_ylabel("Hot video share (% with views > 4,094)")
    axes[0].set_xlabel("Publication year")
    axes[0].set_title("Hot share by publication year (mature >= 28 days)")
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[0].grid(axis="y", alpha=0.2)

    for bar, (_, row) in zip(bars_y, y_grp.iterrows()):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.0,
            f"{h:.1f}%\n({row['med_views']/1000:.1f}k)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

    # Right: Within 2026 month-by-month + excluded <28d bar
    labels_26 = [ym[5:] for ym in m26_grp.index] + [">=10/30\n(<28d)"]
    hot_26 = list(m26_grp["hot_pct"].values) + [100.0 * float(recent["hot"].mean()) if len(recent) else 0.0]
    med_26 = list(m26_grp["med_views"].values) + [float(recent["views"].median()) if len(recent) else 0.0]
    colors_26 = [TEAL] * len(m26_grp) + [GRAY]

    x_26 = np.arange(len(labels_26))
    bars_26 = axes[1].bar(x_26, hot_26, color=colors_26, width=0.68)
    axes[1].axhline(25.0, color=GOLD, linestyle="--", linewidth=1.2)
    axes[1].set_xticks(x_26, labels=labels_26)
    axes[1].set_ylim(0, max(45.0, max(hot_26) + 12.0))
    axes[1].set_ylabel("Hot video share (%)")
    axes[1].set_xlabel("2026 publication month (10/30+ excluded pre-test)")
    axes[1].set_title("Within-2026 monthly hot share & 28-day recency drop")
    axes[1].grid(axis="y", alpha=0.2)

    for bar, h, mv in zip(bars_26, hot_26, med_26):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.8,
            f"{h:.1f}%\n({mv/1000:.1f}k)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    fig.suptitle("YouTube training set: publication time vs. hot-video rate (label: med. views)")
    fig.tight_layout()
    fig.savefig(out_dir / "05_hot_by_publish_time.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== By Publication Year (Mature Train) ===")
    print(y_grp.round(2).to_string())
    print("\n=== Within 2026 by Month (Mature Train) ===")
    print(m26_grp.round(2).to_string())
    if len(recent):
        print(f"\nExcluded <28d (>= {CUTOFF}): n={len(recent)}, hot_pct={100*recent['hot'].mean():.2f}%, med_views={recent['views'].median():.1f}")


def plot_duration(mature: pd.DataFrame, out_dir: Path):
    order = ["<=30s", "31-60s", "1-3m", "3-10m", "10-30m", "30-60m", ">60m"]
    mature = mature.copy()
    mature["dbin"] = mature["duration_seconds"].map(duration_bin)

    d_grp = mature.groupby("dbin").agg(
        n=("views", "size"),
        hot_pct=("hot", lambda s: 100.0 * s.mean()),
        q25=("views", lambda s: np.quantile(s, 0.25)),
        med=("views", "median"),
        q75=("views", lambda s: np.quantile(s, 0.75)),
    ).reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(order))

    # Left: Hot share across duration bins
    colors = [ORANGE, ORANGE, TEAL, TEAL, BLUE, BLUE, NAVY]
    bars = axes[0].bar(x, d_grp["hot_pct"].values, color=colors, width=0.65)
    axes[0].axhline(25.0, color=GOLD, linestyle="--", linewidth=1.2, label="Overall train hot share (~25%)")
    axes[0].set_xticks(x, labels=order, rotation=20)
    axes[0].set_ylim(0, max(45.0, float(d_grp["hot_pct"].max()) + 10.0))
    axes[0].set_ylabel("Hot video share (% with views > 4,094)")
    axes[0].set_xlabel("Video duration bucket")
    axes[0].set_title("Hot share across video duration (U-shaped pattern)")
    axes[0].legend(loc="upper center", fontsize=8.5, frameon=True)
    axes[0].grid(axis="y", alpha=0.2)

    for bar, (_, row) in zip(bars, d_grp.iterrows()):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.8,
            f"{h:.1f}%\n(n={int(row['n'])})",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

    # Right: Median views + IQR across duration bins
    med = d_grp["med"].values
    err_low = med - d_grp["q25"].values
    err_high = d_grp["q75"].values - med

    axes[1].axhline(Q75_VIEWS, color=GOLD, linestyle="--", linewidth=1.3, label=f"Hot threshold (q75 = {int(Q75_VIEWS):,})")
    axes[1].errorbar(
        x, med, yerr=[err_low, err_high],
        fmt="o-", color=NAVY, ecolor=BLUE, elinewidth=2.2, capsize=5, markersize=6,
        label="Median views (error bar: 25th-75th pct)"
    )
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, labels=order, rotation=20)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else str(v)))
    axes[1].set_ylabel("Cumulative views (log scale)")
    axes[1].set_xlabel("Video duration bucket")
    axes[1].set_title("Views median and IQR across duration")
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)
    axes[1].grid(axis="y", which="both", alpha=0.2)

    for xi, mv in zip(x, med):
        axes[1].text(xi, mv * 1.12, f"{int(mv):,}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("YouTube training set: video duration vs. hot-video rate and views")
    fig.tight_layout()
    fig.savefig(out_dir / "06_hot_by_duration.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== By Duration Bucket (Mature Train) ===")
    print(d_grp.round(2).to_string())


def main():
    setup_style()
    out_dir = Path("plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("prepared/train.csv.gz")
    df = df[df["has_thumbnail"] == True].copy()
    df["hot"] = (df["views"] > Q75_VIEWS).astype(int)

    mature = df[df["publish_date"] < CUTOFF].copy()
    recent = df[df["publish_date"] >= CUTOFF].copy()

    print(f"Loaded train with thumbnails: total={len(df)}, mature={len(mature)}, recent_lt28d={len(recent)}")
    plot_publish_time(mature, recent, out_dir)
    plot_duration(mature, out_dir)
    print("\nSaved plots/05_hot_by_publish_time.png and plots/06_hot_by_duration.png")


if __name__ == "__main__":
    main()