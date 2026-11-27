import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    train = pd.read_csv("prepared/train.csv.gz")
    val = pd.read_csv("prepared/validation.csv.gz")

    q75_views = float(np.quantile(train["views"], 0.75))
    train_hot = train["views"] > q75_views
    val_hot = val["views"] > q75_views

    dur = train["duration_seconds"]
    duration_buckets = {
        "le_60s": int((dur <= 60).sum()),
        "61_to_180s": int(((dur > 60) & (dur <= 180)).sum()),
        "181_to_600s": int(((dur > 180) & (dur <= 600)).sum()),
        "gt_600s": int((dur > 600).sum()),
    }

    year_counts_train = {int(k): int(v) for k, v in train["year"].value_counts().sort_index().items()}
    year_counts_val = {int(k): int(v) for k, v in val["year"].value_counts().sort_index().items()}

    form_cols = [
        "log_length",
        "digit_fraction",
        "punctuation_fraction",
        "has_question",
        "has_exclamation",
        "has_ellipsis",
        "has_bracket",
    ]
    form_means = {
        "hot": {col: round(float(train.loc[train_hot, col].mean()), 4) for col in form_cols},
        "not_hot": {col: round(float(train.loc[~train_hot, col].mean()), 4) for col in form_cols},
    }

    summary = {
        "train_rows": len(train),
        "val_rows": len(val),
        "train_date_range": [str(train["publish_date"].min()), str(train["publish_date"].max())],
        "val_date_range": [str(val["publish_date"].min()), str(val["publish_date"].max())],
        "year_counts_train": year_counts_train,
        "year_counts_val": year_counts_val,
        "train_duration_buckets": duration_buckets,
        "train_duration_quantiles": {
            q: float(dur.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        },
        "views_target": {
            "train_q75": q75_views,
            "train_positive_count": int(train_hot.sum()),
            "train_positive_share": round(float(train_hot.mean()), 4),
            "val_positive_count": int(val_hot.sum()),
            "val_positive_share": round(float(val_hot.mean()), 4),
            "train_views_quantiles": {
                q: float(train["views"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
            },
        },
        "views_vs_engaged_corr_train": round(float(train["views"].corr(train["engaged_views"])), 6),
        "train_impressions_gates": {
            "impressions_eq_0": int((train["impressions"] == 0).sum()),
            "impressions_lt_100": int((train["impressions"] < 100).sum()),
            "impressions_ge_1000": int((train["impressions"] >= 1000).sum()),
            "views_ge_200": int((train["views"] >= 200).sum()),
            "views_ge_500": int((train["views"] >= 500).sum()),
        },
        "secondary_outcomes_train_quantiles": {
            col: {q: round(float(train[col].dropna().quantile(q)), 4) for q in (0.25, 0.5, 0.75, 0.9)}
            for col in ("impressions_ctr_pct", "avg_percentage_viewed", "subscribers_gained", "likes")
        },
        "train_form_feature_means": form_means,
    }

    Path("prepared/eda_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()