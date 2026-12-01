import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#1c355e"
GRAY = "#8a94a6"
TEAL = "#4a8c82"
GOLD = "#b8860b"


def main():
    plt.rcParams.update({
        "font.size": 10.5,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    res = json.loads(Path("final_test/results.json").read_text(encoding="utf-8"))
    stages = [
        ("Views\n(Primary)", {m: res["primary_models"][m]["test"]["ap"] for m in ("B", "BI", "BTI")}),
        ("Impressions\n(Reach)", {m: res["funnel_tasks"]["impressions_q75"]["models"][m]["test"]["ap"] for m in ("B", "BI", "BTI")}),
        ("CTR\n(Click Appeal)", {m: res["funnel_tasks"]["ctr_q75_imp1000"]["models"][m]["test"]["ap"] for m in ("B", "BI", "BTI")}),
        ("Subs / 1k Views\n(Conversion)", {m: res["funnel_tasks"]["subs_per_1k_views_q75"]["models"][m]["test"]["ap"] for m in ("B", "BI", "BTI")}),
    ]

    specs = [
        ("B", "Background B", GRAY),
        ("BI", "B + Image (ResNet18)", TEAL),
        ("BTI", "B + Title + Image", NAVY),
    ]

    x = np.arange(len(stages))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.5, 4.6))

    for i, (mkey, mlabel, color) in enumerate(specs):
        offset = (i - 1) * width
        vals = [s[1][mkey] for s in stages]
        bars = ax.bar(x + offset, vals, width=width, label=mlabel, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold" if mkey == "BTI" else "normal")

    ax.set_xticks(x, labels=[s[0] for s in stages])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Final Test Average Precision (AP)")
    ax.set_title("YouTube Mechanism Funnel: Packaging Drives Reach & Clicks More Than Conversion")
    ax.legend(ncol=3, loc="upper right", fontsize=9.5, frameon=True)
    ax.grid(axis="y", alpha=0.2)

    out_path = Path("plots/04_youtube_funnel_clean.png")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()