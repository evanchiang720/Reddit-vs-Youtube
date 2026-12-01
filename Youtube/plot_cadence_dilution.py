import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#1c355e"
BLUE = "#356a93"
TEAL = "#2d8a6e"
GRAY = "#8a94a6"
ORANGE = "#bc633a"


def main():
    plt.rcParams.update({
        "font.size": 9.5,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    data = json.loads(Path("exploratory_cadence/results.json").read_text(encoding="utf-8"))
    desc = data["descriptive_train_2024_2026"]
    val_tasks = data["validation_tasks"]

    fig = plt.figure(figsize=(12.2, 4.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], hspace=0.55, wspace=0.52)

    # Top-left: Shorts median impressions by same-day other Shorts
    ax_top = fig.add_subplot(gs[0, 0])
    s_bins = ["0", "1", "2+"]
    s_imp = [desc["short_le180s"]["by_same_day_other_shorts"][k]["med_impressions"] / 1000.0 for k in s_bins]
    bars_s = ax_top.bar(["0 other", "1 other", "2+ other"], s_imp, color=[NAVY, BLUE, ORANGE], width=0.55)
    ax_top.set_ylim(0, 18.5)
    ax_top.set_ylabel("Med. imp. (k)")
    ax_top.set_title("A1. Shorts (<=180s): Impressions vs. same-day Shorts", fontsize=10, fontweight="bold", pad=8)
    ax_top.grid(axis="y", alpha=0.2)
    for idx, (bar, v) in enumerate(zip(bars_s, s_imp)):
        tag = f"{v:.1f}k (-52%)" if idx == 2 else f"{v:.1f}k"
        ax_top.text(bar.get_x() + bar.get_width() / 2.0, v + 0.5, tag, ha="center", va="bottom", fontsize=8.5,
                    fontweight="bold" if idx == 2 else "normal")

    # Bottom-left: Long-form median views by same-day Shorts / Longs
    ax_bot = fig.add_subplot(gs[1, 0])
    l_labels = ["0 Shorts", "2+ Shorts", "0 Longs", "1+ Longs"]
    l_vals = [
        desc["long_gt180s"]["by_same_day_other_shorts"]["0"]["med_views"],
        desc["long_gt180s"]["by_same_day_other_shorts"]["2+"]["med_views"],
        desc["long_gt180s"]["by_same_day_other_longs"]["0"]["med_views"],
        desc["long_gt180s"]["by_same_day_other_longs"]["1+"]["med_views"],
    ]
    l_ctrs = [
        desc["long_gt180s"]["by_same_day_other_shorts"]["0"]["med_ctr"],
        desc["long_gt180s"]["by_same_day_other_shorts"]["2+"]["med_ctr"],
        desc["long_gt180s"]["by_same_day_other_longs"]["0"]["med_ctr"],
        desc["long_gt180s"]["by_same_day_other_longs"]["1+"]["med_ctr"],
    ]
    bars_l = ax_bot.bar(l_labels, l_vals, color=[NAVY, ORANGE, TEAL, GRAY], width=0.55)
    ax_bot.set_ylim(0, 2650)
    ax_bot.set_ylabel("Med. views")
    ax_bot.set_title("A2. Long (>180s): Views & CTR vs. same-day uploads", fontsize=10, fontweight="bold", pad=8)
    ax_bot.grid(axis="y", alpha=0.2)
    for bar, v, c in zip(bars_l, l_vals, l_ctrs):
        ax_bot.text(bar.get_x() + bar.get_width() / 2.0, v + 50, f"{int(v):,}\n({c:.1f}%)",
                    ha="center", va="bottom", fontsize=8)

    # Right: Forest plot of validation delta AP
    ax_r = fig.add_subplot(gs[:, 1])
    comp_specs = [
        ("Views\n(B+cad - B)", val_tasks["views"]["bootstrap"]["comparisons"]["B_cad_minus_B"], BLUE),
        ("Impressions\n(B+cad - B)", val_tasks["impressions"]["bootstrap"]["comparisons"]["B_cad_minus_B"], GRAY),
        ("CTR\n(B+cad - B)", val_tasks["ctr_imp1000"]["bootstrap"]["comparisons"]["B_cad_minus_B"], NAVY),
        ("CTR\n(BTI+cad - BTI)", val_tasks["ctr_imp1000"]["bootstrap"]["comparisons"]["BTI_cad_minus_BTI"], TEAL),
    ]

    labels_r = [c[0] for c in comp_specs][::-1]
    pts = [c[1]["point"] for c in comp_specs][::-1]
    lows = [c[1]["point"] - c[1]["interval_95"][0] for c in comp_specs][::-1]
    highs = [c[1]["interval_95"][1] - c[1]["point"] for c in comp_specs][::-1]
    cols = [c[2] for c in comp_specs][::-1]

    y = np.arange(len(labels_r))
    ax_r.axvline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    for idx in range(len(labels_r)):
        ax_r.errorbar(
            pts[idx], y[idx], xerr=[[lows[idx]], [highs[idx]]],
            fmt="o", color=cols[idx], ecolor=cols[idx], elinewidth=2.2, capsize=4.5, markersize=6.5
        )
        ax_r.text(pts[idx], y[idx] + 0.14, f"{pts[idx]:+.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax_r.set_yticks(y, labels=labels_r)
    ax_r.set_ylim(-0.5, 3.65)
    ax_r.set_xlim(-0.02, 0.165)
    ax_r.set_xlabel("Validation delta AP (1,000 paired bootstrap draws, 95% CI)")
    ax_r.set_title("B. Incremental AP from upload cadence (n = 930)", fontsize=10, fontweight="bold", pad=12)
    ax_r.grid(axis="x", alpha=0.2)

    out_path = Path("plots/07_youtube_cadence_dilution.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()