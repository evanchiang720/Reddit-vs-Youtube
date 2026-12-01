import numpy as np
import pandas as pd


def dur_bucket(sec: float) -> str:
    if sec <= 60:
        return "01_le_60s"
    if sec <= 180:
        return "02_61_to_180s"
    if sec <= 600:
        return "03_181_to_600s"
    return "04_gt_600s"


def main():
    df = pd.read_csv("prepared/train.csv.gz")
    df = df[(df["has_thumbnail"] == True) & (df["publish_date"] < "2026-10-30")].copy()
    q75 = 4094.0
    df["hot"] = (df["views"] > q75).astype(int)
    df["dur_bucket"] = df["duration_seconds"].map(dur_bucket)
    df["ym"] = df["publish_date"].str.slice(0, 7)

    print("=== 1. By Publication Year (Train mature, N=4482) ===")
    y_grp = df.groupby("year").agg(
        n=("views", "size"),
        med_views=("views", "median"),
        p75_views=("views", lambda s: np.quantile(s, 0.75)),
        hot_rate=("hot", "mean"),
        short_share=("duration_seconds", lambda s: (s <= 180).mean()),
    )
    print(y_grp.round(3).to_string())

    print("\n=== 2. By Duration Bucket (Train mature) ===")
    d_grp = df.groupby("dur_bucket").agg(
        n=("views", "size"),
        med_views=("views", "median"),
        med_imp=("impressions", "median"),
        med_ctr=("impressions_ctr_pct", "median"),
        hot_rate=("hot", "mean"),
    )
    print(d_grp.round(3).to_string())

    print("\n=== 3. Within 2026 Month-by-Month (Pure age/accumulation check) ===")
    m26 = df[df["year"] == 2026].groupby("ym").agg(
        n=("views", "size"),
        med_views=("views", "median"),
        hot_rate=("hot", "mean"),
        short_share=("duration_seconds", lambda s: (s <= 180).mean()),
    )
    print(m26.round(3).to_string())


if __name__ == "__main__":
    main()