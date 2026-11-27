import json
from pathlib import Path
import unicodedata
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 20261124
REPLICATES = 1000
MATURITY_CUTOFF = "2026-10-30"
SHORT_MAX_SECONDS = 180

FORM_FEATURES = [
    "log_length",
    "digit_fraction",
    "punctuation_fraction",
    "has_question",
    "has_exclamation",
    "has_ellipsis",
    "has_bracket",
]

CADENCE_FEATURES = [
    "same_day_shorts_other",
    "same_day_long_other",
    "past3d_shorts",
    "past3d_long",
    "past7d_shorts",
    "past7d_long",
]


def normalize_title(title: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(title)).casefold().split())


def weekday_cyclic(weekday_series: pd.Series) -> np.ndarray:
    w = weekday_series.to_numpy(dtype=np.float64)
    return np.column_stack((np.sin(2.0 * np.pi * w / 7.0), np.cos(2.0 * np.pi * w / 7.0)))


def compute_cadence_table(schedule_df: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(schedule_df["publish_date"])
    days = (dates - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int64)
    is_short = (schedule_df["duration_seconds"] <= SHORT_MAX_SECONDS).to_numpy(dtype=bool)

    short_by_day = {}
    long_by_day = {}
    for d, sh in zip(days, is_short):
        if sh:
            short_by_day[int(d)] = short_by_day.get(int(d), 0) + 1
        else:
            long_by_day[int(d)] = long_by_day.get(int(d), 0) + 1

    rows = []
    for d, sh in zip(days, is_short):
        di = int(d)
        same_s = short_by_day.get(di, 0) - (1 if sh else 0)
        same_l = long_by_day.get(di, 0) - (0 if sh else 1)
        p3_s = sum(short_by_day.get(di - k, 0) for k in range(1, 4))
        p3_l = sum(long_by_day.get(di - k, 0) for k in range(1, 4))
        p7_s = sum(short_by_day.get(di - k, 0) for k in range(1, 8))
        p7_l = sum(long_by_day.get(di - k, 0) for k in range(1, 8))
        rows.append((same_s, same_l, p3_s, p3_l, p7_s, p7_l))

    cad = pd.DataFrame(rows, columns=CADENCE_FEATURES)
    cad["video_id"] = schedule_df["video_id"].values
    return cad


def paired_bootstrap_ap(y_true: np.ndarray, preds: dict[str, np.ndarray], pairs: list[tuple[str, str]]) -> dict:
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(y_true)
    deltas = {f"{a}_minus_{b}": [] for a, b in pairs}
    valid_count = 0

    for _ in range(REPLICATES):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) != 2:
            continue
        valid_count += 1
        cache = {}
        for a, b in pairs:
            if a not in cache:
                cache[a] = float(average_precision_score(yt, preds[a][idx]))
            if b not in cache:
                cache[b] = float(average_precision_score(yt, preds[b][idx]))
            deltas[f"{a}_minus_{b}"].append(cache[a] - cache[b])

    out = {}
    for a, b in pairs:
        key = f"{a}_minus_{b}"
        point = float(average_precision_score(y_true, preds[a]) - average_precision_score(y_true, preds[b]))
        ci = np.percentile(deltas[key], [2.5, 97.5], method="linear").tolist() if valid_count > 0 else None
        out[key] = {"point": point, "interval_95": ci}
    return {"valid": valid_count, "comparisons": out}


def descriptive_interaction_report(train_df: pd.DataFrame) -> dict:
    recent = train_df[train_df["year"] >= 2024].copy()
    recent["format"] = np.where(recent["duration_seconds"] <= SHORT_MAX_SECONDS, "short_le180s", "long_gt180s")
    recent["same_s_bin"] = np.where(
        recent["same_day_shorts_other"] == 0, "0",
        np.where(recent["same_day_shorts_other"] == 1, "1", "2+")
    )
    recent["same_l_bin"] = np.where(recent["same_day_long_other"] == 0, "0", "1+")

    report = {}
    for fmt in ("short_le180s", "long_gt180s"):
        sub = recent[recent["format"] == fmt]
        by_shorts = {}
        for k in ("0", "1", "2+"):
            g = sub[sub["same_s_bin"] == k]
            by_shorts[k] = {
                "n": int(len(g)),
                "med_views": float(g["views"].median()) if len(g) else None,
                "med_impressions": float(g["impressions"].median()) if len(g) else None,
                "med_ctr": float(g["impressions_ctr_pct"].median()) if len(g) else None,
            }
        by_longs = {}
        for k in ("0", "1+"):
            g = sub[sub["same_l_bin"] == k]
            by_longs[k] = {
                "n": int(len(g)),
                "med_views": float(g["views"].median()) if len(g) else None,
                "med_impressions": float(g["impressions"].median()) if len(g) else None,
                "med_ctr": float(g["impressions_ctr_pct"].median()) if len(g) else None,
            }
        report[fmt] = {"n_total": int(len(sub)), "by_same_day_other_shorts": by_shorts, "by_same_day_other_longs": by_longs}
    return report


def evaluate_cadence_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    img_tr: np.ndarray,
    img_va: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
) -> dict:
    year_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
    y_tr_oh = year_enc.fit_transform(train_df[["year"]])
    y_va_oh = year_enc.transform(val_df[["year"]])

    dur_scaler = StandardScaler()
    d_tr = dur_scaler.fit_transform(np.log1p(train_df[["duration_seconds"]].to_numpy(dtype=np.float64)))
    d_va = dur_scaler.transform(np.log1p(val_df[["duration_seconds"]].to_numpy(dtype=np.float64)))

    w_tr = weekday_cyclic(train_df["weekday"])
    w_va = weekday_cyclic(val_df["weekday"])

    b_tr = sparse.hstack((y_tr_oh, sparse.csr_matrix(w_tr), sparse.csr_matrix(d_tr)), format="csr")
    b_va = sparse.hstack((y_va_oh, sparse.csr_matrix(w_va), sparse.csr_matrix(d_va)), format="csr")

    cad_scaler = StandardScaler()
    c_tr = cad_scaler.fit_transform(train_df[CADENCE_FEATURES].to_numpy(dtype=np.float64))
    c_va = cad_scaler.transform(val_df[CADENCE_FEATURES].to_numpy(dtype=np.float64))
    c_tr_sp, c_va_sp = sparse.csr_matrix(c_tr), sparse.csr_matrix(c_va)

    form_scaler = StandardScaler()
    f_tr = form_scaler.fit_transform(train_df[FORM_FEATURES].to_numpy(dtype=np.float64))
    f_va = form_scaler.transform(val_df[FORM_FEATURES].to_numpy(dtype=np.float64))
    f_tr_sp, f_va_sp = sparse.csr_matrix(f_tr), sparse.csr_matrix(f_va)

    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(1, 3), min_df=5, max_df=1.0,
        max_features=10000, norm="l2", use_idf=True, smooth_idf=True,
        sublinear_tf=False, lowercase=False, dtype=np.float64,
    )
    tf_tr = vec.fit_transform([normalize_title(t) for t in train_df["title"]])
    tf_va = vec.transform([normalize_title(t) for t in val_df["title"]])

    svd = TruncatedSVD(n_components=64, random_state=SEED)
    sv_tr = svd.fit_transform(tf_tr)
    sv_va = svd.transform(tf_va)

    i_tr_sp, i_va_sp = sparse.csr_matrix(img_tr), sparse.csr_matrix(img_va)

    linear_specs = {
        "B": (b_tr, b_va),
        "B_cad": (sparse.hstack((b_tr, c_tr_sp), format="csr"), sparse.hstack((b_va, c_va_sp), format="csr")),
        "BTI": (sparse.hstack((b_tr, f_tr_sp, tf_tr, i_tr_sp), format="csr"),
                sparse.hstack((b_va, f_va_sp, tf_va, i_va_sp), format="csr")),
        "BTI_cad": (sparse.hstack((b_tr, c_tr_sp, f_tr_sp, tf_tr, i_tr_sp), format="csr"),
                    sparse.hstack((b_va, c_va_sp, f_va_sp, tf_va, i_va_sp), format="csr")),
    }

    b_tr_d, b_va_d = b_tr.toarray(), b_va.toarray()
    nl_specs = {
        "NL_B": (b_tr_d, b_va_d),
        "NL_B_cad": (np.hstack((b_tr_d, c_tr)), np.hstack((b_va_d, c_va))),
        "NL_BTI": (np.hstack((b_tr_d, f_tr, sv_tr, img_tr)), np.hstack((b_va_d, f_va, sv_va, img_va))),
        "NL_BTI_cad": (np.hstack((b_tr_d, c_tr, f_tr, sv_tr, img_tr)), np.hstack((b_va_d, c_va, f_va, sv_va, img_va))),
    }

    val_preds = {}
    ap_scores = {}

    for name, (xtr, xva) in linear_specs.items():
        clf = LogisticRegression(C=1.0, solver="lbfgs", fit_intercept=True, tol=1e-4, max_iter=1000)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            clf.fit(xtr, y_tr)
        s_va = clf.decision_function(xva)
        val_preds[name] = s_va
        ap_scores[name] = float(average_precision_score(y_va, s_va))

    for name, (xtr, xva) in nl_specs.items():
        clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0, random_state=SEED,
        )
        clf.fit(xtr, y_tr)
        s_va = clf.predict_proba(xva)[:, 1]
        val_preds[name] = s_va
        ap_scores[name] = float(average_precision_score(y_va, s_va))

    short_mask = (val_df["duration_seconds"] <= SHORT_MAX_SECONDS).to_numpy()
    long_mask = ~short_mask
    by_format = {
        "short_le180s": {name: float(average_precision_score(y_va[short_mask], s[short_mask])) for name, s in val_preds.items()},
        "long_gt180s": {name: float(average_precision_score(y_va[long_mask], s[long_mask])) for name, s in val_preds.items()},
    }

    boot = paired_bootstrap_ap(
        y_va, val_preds,
        [("B_cad", "B"), ("BTI_cad", "BTI"), ("NL_B_cad", "NL_B"), ("NL_BTI_cad", "NL_BTI")],
    )
    return {"val_ap": ap_scores, "by_format_val_ap": by_format, "bootstrap": boot}


def main():
    schedule = pd.read_csv("prepared/youtube_cleaned.csv.gz", usecols=["video_id", "publish_date", "duration_seconds"])
    cad_df = compute_cadence_table(schedule)

    train_df = pd.read_csv("prepared/train.csv.gz")
    val_df = pd.read_csv("prepared/validation.csv.gz")

    train_df = train_df[(train_df["has_thumbnail"] == True) & (train_df["publish_date"] < MATURITY_CUTOFF)].merge(cad_df, on="video_id", how="left")
    val_df = val_df[(val_df["has_thumbnail"] == True) & (val_df["publish_date"] < MATURITY_CUTOFF)].merge(cad_df, on="video_id", how="left")

    img_features = np.load("features_resnet18/features_l2.npy", allow_pickle=False)
    img_ids = json.loads(Path("features_resnet18/video_ids.json").read_text(encoding="utf-8"))
    id_to_idx = {vid: i for i, vid in enumerate(img_ids)}
    img_tr = img_features[[id_to_idx[vid] for vid in train_df["video_id"]]].astype(np.float64)
    img_va = img_features[[id_to_idx[vid] for vid in val_df["video_id"]]].astype(np.float64)

    desc = descriptive_interaction_report(train_df)

    tasks = {}
    q75_views = float(np.quantile(train_df["views"], 0.75))
    tasks["views"] = evaluate_cadence_models(
        train_df, val_df, img_tr, img_va,
        (train_df["views"].to_numpy() > q75_views).astype(np.int64),
        (val_df["views"].to_numpy() > q75_views).astype(np.int64),
    )

    q75_imp = float(np.quantile(train_df["impressions"], 0.75))
    tasks["impressions"] = evaluate_cadence_models(
        train_df, val_df, img_tr, img_va,
        (train_df["impressions"].to_numpy() > q75_imp).astype(np.int64),
        (val_df["impressions"].to_numpy() > q75_imp).astype(np.int64),
    )

    tr_ctr_m = (train_df["impressions"] >= 1000).to_numpy()
    va_ctr_m = (val_df["impressions"] >= 1000).to_numpy()
    q75_ctr = float(np.quantile(train_df.loc[tr_ctr_m, "impressions_ctr_pct"], 0.75))
    tasks["ctr_imp1000"] = evaluate_cadence_models(
        train_df.loc[tr_ctr_m].reset_index(drop=True),
        val_df.loc[va_ctr_m].reset_index(drop=True),
        img_tr[tr_ctr_m], img_va[va_ctr_m],
        (train_df.loc[tr_ctr_m, "impressions_ctr_pct"].to_numpy() > q75_ctr).astype(np.int64),
        (val_df.loc[va_ctr_m, "impressions_ctr_pct"].to_numpy() > q75_ctr).astype(np.int64),
    )

    out_dir = Path("exploratory_cadence")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"descriptive_train_2024_2026": desc, "validation_tasks": tasks}
    (out_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("\n=== Descriptive Check (Train 2024-2026 only, within-era) ===")
    for fmt, block in desc.items():
        print(f"\n[{fmt}] total={block['n_total']}")
        print("  By same-day OTHER Shorts (0 vs 1 vs 2+):")
        for k, v in block["by_same_day_other_shorts"].items():
            print(f"    shorts_other={k:<2} n={v['n']:>4} | med_views={v['med_views']} | med_imp={v['med_impressions']} | med_ctr={v['med_ctr']}")
        print("  By same-day OTHER Longs (0 vs 1+):")
        for k, v in block["by_same_day_other_longs"].items():
            print(f"    longs_other={k:<2}  n={v['n']:>4} | med_views={v['med_views']} | med_imp={v['med_impressions']} | med_ctr={v['med_ctr']}")

    print("\n=== Exploratory Validation AP: Does Upload Cadence Add Value? ===")
    print(f"{'Task':<14} {'B':>7} {'B+cad':>7} {'NL_B':>7} {'NL_B+cad':>9} {'NL_BTI':>7} {'NL_BTI+c':>9} | {'NL_B_cad-NL_B 95% CI':>22}")
    print("-" * 92)
    for tname, t in tasks.items():
        ap = t["val_ap"]
        ci = t["bootstrap"]["comparisons"]["NL_B_cad_minus_NL_B"]["interval_95"]
        print(
            f"{tname:<14} {ap['B']:>7.4f} {ap['B_cad']:>7.4f} {ap['NL_B']:>7.4f} {ap['NL_B_cad']:>9.4f} "
            f"{ap['NL_BTI']:>7.4f} {ap['NL_BTI_cad']:>9.4f} | [{ci[0]:>+7.4f}, {ci[1]:>+7.4f}]"
        )


if __name__ == "__main__":
    main()