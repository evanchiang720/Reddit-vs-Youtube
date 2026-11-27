import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

BLUE = "#356a93"
ORANGE = "#bc633a"
TEAL = "#63a097"
GRAY = "#777777"
PURPLE = "#6c5b7b"
GOLD = "#d19c3e"


def setup_style():
    plt.rcParams.update({
        "font.size": 10,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def duration_label(sec: float) -> str:
    if sec <= 60:
        return "<=60s"
    if sec <= 180:
        return "61-180s"
    if sec <= 600:
        return "181-600s"
    return ">600s"


def plot_eda(train_df: pd.DataFrame, out_dir: Path):
    mature = train_df[(train_df["has_thumbnail"] == True) & (train_df["publish_date"] < "2026-10-30")].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    year_counts = mature["year"].value_counts().sort_index()
    axes[0].bar(year_counts.index.astype(str), year_counts.values, color=BLUE)
    axes[0].set_title("Eligible training videos by publication year")
    axes[0].set_xlabel("Publication year")
    axes[0].set_ylabel("Video count")
    axes[0].tick_params(axis="x", rotation=45)

    order = ["<=60s", "61-180s", "181-600s", ">600s"]
    dur_counts = mature["duration_seconds"].map(duration_label).value_counts().reindex(order, fill_value=0)
    axes[1].bar(dur_counts.index, dur_counts.values, color=TEAL)
    axes[1].set_title("Eligible training videos by duration bucket")
    axes[1].set_xlabel("Duration")
    axes[1].set_ylabel("Video count")
    for idx, val in enumerate(dur_counts.values):
        axes[1].text(idx, val + 35, f"{val:,}", ha="center", va="bottom", fontsize=9)

    fig.suptitle(f"YouTube training distribution (N = {len(mature):,}, mature >= 28 days)")
    fig.tight_layout()
    fig.savefig(out_dir / "01_eda_train_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_test_pr(final_res: dict, test_preds: pd.DataFrame, out_dir: Path):
    y_true = test_preds["label"].to_numpy()
    const_ap = final_res["constant_reference"]["test_ap"]

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    specs = [
        ("B", "B (context only)", GRAY, "--"),
        ("BI", "BI (+ ResNet18 image)", TEAL, "-"),
        ("BT_tfidf", "BT_tfidf (+ Chinese char TF-IDF)", ORANGE, "-"),
        ("BTI", "BTI (+ title + image)", BLUE, "-"),
        ("NL_BTI", "NL_BTI (HistGradientBoosting)", PURPLE, "-."),
    ]
    for col_prefix, label_prefix, color, ls in specs:
        scores = test_preds[f"{col_prefix}_score"].to_numpy()
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = final_res["primary_models"][col_prefix]["test"]["ap"]
        ax.step(recall, precision, where="post", linewidth=1.6, linestyle=ls, color=color,
                label=f"{label_prefix}: AP {ap:.4f}")

    ax.axhline(const_ap, color="#333333", linestyle=":", linewidth=1.1, label=f"Constant baseline: AP {const_ap:.4f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
           title="YouTube final test precision-recall curves (views > train q75)")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_dir / "02_test_pr_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_bootstrap_deltas(final_res: dict, out_dir: Path):
    comps = final_res["primary_bootstrap"]["comparisons"]
    keys = [
        ("BT_form_minus_B", "BT_form - B (7 form features)"),
        ("BI_minus_B", "BI - B (+ ResNet18 image)"),
        ("BT_tfidf_minus_B", "BT_tfidf - B (+ char TF-IDF)"),
        ("BTI_minus_BI", "BTI - BI (+ title on top of image)"),
        ("BTI_minus_BT_tfidf", "BTI - BT_tfidf (+ image on top of title)"),
        ("NL_BT_minus_NL_B", "NL_BT - NL_B (nonlinear + title)"),
        ("NL_BI_minus_NL_B", "NL_BI - NL_B (nonlinear + image)"),
        ("NL_BTI_minus_BTI", "NL_BTI - BTI (nonlinear vs linear)"),
    ]

    labels = [lbl for _, lbl in keys][::-1]
    points = [comps[k]["point"] for k, _ in keys][::-1]
    lows = [comps[k]["point"] - comps[k]["interval_95"][0] for k, _ in keys][::-1]
    highs = [comps[k]["interval_95"][1] - comps[k]["point"] for k, _ in keys][::-1]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    y = np.arange(len(labels))
    colors = [TEAL if (p - lo > 0 or p + hi < 0) else GRAY for p, lo, hi in zip(points, lows, highs)]

    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    for idx in range(len(labels)):
        ax.errorbar(
            points[idx], y[idx],
            xerr=[[lows[idx]], [highs[idx]]],
            fmt="o", color=colors[idx], ecolor=colors[idx], elinewidth=2.0, capsize=4, markersize=6
        )
        ax.text(points[idx], y[idx] + 0.18, f"{points[idx]:+.4f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_yticks(y, labels=labels)
    ax.set_xlabel("Test AP difference (1,000 paired bootstrap replicates, 95% CI)")
    ax.set_title("YouTube final test: incremental AP gains and 95% intervals")
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_dir / "03_test_bootstrap_deltas.png", bbox_inches="tight")
    plt.close(fig)


def plot_funnel(final_res: dict, out_dir: Path):
    tasks = [
        ("Views\n(Primary)", {m: final_res["primary_models"][m]["test"]["ap"] for m in ("B", "BT_tfidf", "BI", "BTI", "NL_B", "NL_BTI")}),
        ("Impressions\n(Reach)", {m: final_res["funnel_tasks"]["impressions_q75"]["models"][m]["test"]["ap"] for m in ("B", "BT_tfidf", "BI", "BTI", "NL_B", "NL_BTI")}),
        ("CTR\n(Imp>=1000)", {m: final_res["funnel_tasks"]["ctr_q75_imp1000"]["models"][m]["test"]["ap"] for m in ("B", "BT_tfidf", "BI", "BTI", "NL_B", "NL_BTI")}),
        ("Retention\n(By Duration)", {m: final_res["funnel_tasks"]["retention_q75_by_duration"]["models"][m]["test"]["ap"] for m in ("B", "BT_tfidf", "BI", "BTI", "NL_B", "NL_BTI")}),
        ("Subs Gained\n(Volume)", {m: final_res["funnel_tasks"]["subscribers_gained_q75"]["models"][m]["test"]["ap"] for m in ("B", "BT_tfidf", "BI", "BTI", "NL_B", "NL_BTI")}),
        ("Subs / 1k Views\n(Conversion)", {m: final_res["funnel_tasks"]["subs_per_1k_views_q75"]["models"][m]["test"]["ap"] for m in ("B", "BT_tfidf", "BI", "BTI", "NL_B", "NL_BTI")}),
    ]

    model_specs = [
        ("B", "B (Context)", GRAY),
        ("BI", "BI (+Image)", TEAL),
        ("BT_tfidf", "BT_tfidf (+Title)", ORANGE),
        ("BTI", "BTI (+Title+Image)", BLUE),
        ("NL_B", "NL_B (Nonlinear Context)", GOLD),
        ("NL_BTI", "NL_BTI (Nonlinear All)", PURPLE),
    ]

    x = np.arange(len(tasks))
    width = 0.13
    fig, ax = plt.subplots(figsize=(12, 5.2))

    for i, (mkey, mlabel, color) in enumerate(model_specs):
        offset = (i - (len(model_specs) - 1) / 2.0) * width
        vals = [t[1][mkey] for t in tasks]
        ax.bar(x + offset, vals, width=width, label=mlabel, color=color)

    ax.set_xticks(x, labels=[t[0] for t in tasks])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Test Average Precision (AP)")
    ax.set_title("YouTube funnel final test AP across context, title, image, and nonlinear models")
    ax.legend(ncol=3, loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_dir / "04_youtube_funnel_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    out_dir = Path("plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv("prepared/train.csv.gz")
    final_res = json.loads(Path("final_test/results.json").read_text(encoding="utf-8"))
    test_preds = pd.read_csv("final_test/test_predictions.csv.gz")

    plot_eda(train_df, out_dir)
    plot_test_pr(final_res, test_preds, out_dir)
    plot_bootstrap_deltas(final_res, out_dir)
    plot_funnel(final_res, out_dir)

    generated = sorted(p.name for p in out_dir.glob("*.png"))
    print("Generated plots:", generated)


if __name__ == "__main__":
    main()