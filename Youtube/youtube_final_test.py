import argparse
import json
from pathlib import Path
import time
import unicodedata
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 20261124
REPLICATES = 1000
MATURITY_CUTOFF = "2026-10-30"

FORM_FEATURES = [
    "log_length",
    "digit_fraction",
    "punctuation_fraction",
    "has_question",
    "has_exclamation",
    "has_ellipsis",
    "has_bracket",
]


def normalize_title(title: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(title)).casefold().split())


def weekday_cyclic(weekday_series: pd.Series) -> np.ndarray:
    w = weekday_series.to_numpy(dtype=np.float64)
    return np.column_stack((np.sin(2.0 * np.pi * w / 7.0), np.cos(2.0 * np.pi * w / 7.0)))


def duration_bucket(sec: float) -> str:
    if sec <= 60:
        return "le_60s"
    if sec <= 600:
        return "61_to_600s"
    return "gt_600s"


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray, buckets: np.ndarray) -> dict:
    out = {
        "posts": int(len(y_true)),
        "positives": int(y_true.sum()),
        "positive_fraction": float(y_true.mean()),
        "ap": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "by_duration": {},
    }
    for b in ("le_60s", "61_to_600s", "gt_600s"):
        mask = buckets == b
        yb = y_true[mask]
        sb = scores[mask]
        two_class = len(np.unique(yb)) == 2
        out["by_duration"][b] = {
            "posts": int(mask.sum()),
            "positives": int(yb.sum()),
            "positive_fraction": float(yb.mean()) if mask.sum() > 0 else None,
            "ap": float(average_precision_score(yb, sb)) if two_class else None,
            "roc_auc": float(roc_auc_score(yb, sb)) if two_class else None,
        }
    return out


def paired_bootstrap_ap(
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> dict:
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(y_true)
    deltas = {f"{a}_minus_{b}": [] for a, b in pairs}
    valid_count = 0
    invalid_count = 0

    for _ in range(replicates):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) != 2:
            invalid_count += 1
            continue
        valid_count += 1
        ap_cache = {}
        for a, b in pairs:
            if a not in ap_cache:
                ap_cache[a] = float(average_precision_score(yt, preds[a][idx]))
            if b not in ap_cache:
                ap_cache[b] = float(average_precision_score(yt, preds[b][idx]))
            deltas[f"{a}_minus_{b}"].append(ap_cache[a] - ap_cache[b])

    comparisons = {}
    for a, b in pairs:
        key = f"{a}_minus_{b}"
        point = float(average_precision_score(y_true, preds[a]) - average_precision_score(y_true, preds[b]))
        ci = np.percentile(deltas[key], [2.5, 97.5], method="linear").tolist() if valid_count > 0 else None
        comparisons[key] = {"point": point, "interval_95": ci}

    return {
        "replicates": replicates,
        "valid": valid_count,
        "invalid": invalid_count,
        "seed": seed,
        "comparisons": comparisons,
    }


def build_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    img_tr: np.ndarray,
    img_va: np.ndarray,
    img_te: np.ndarray,
):
    year_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
    y_tr_oh = year_enc.fit_transform(train_df[["year"]])
    y_va_oh = year_enc.transform(val_df[["year"]])
    y_te_oh = year_enc.transform(test_df[["year"]])

    dur_scaler = StandardScaler()
    d_tr = dur_scaler.fit_transform(np.log1p(train_df[["duration_seconds"]].to_numpy(dtype=np.float64)))
    d_va = dur_scaler.transform(np.log1p(val_df[["duration_seconds"]].to_numpy(dtype=np.float64)))
    d_te = dur_scaler.transform(np.log1p(test_df[["duration_seconds"]].to_numpy(dtype=np.float64)))

    w_tr = weekday_cyclic(train_df["weekday"])
    w_va = weekday_cyclic(val_df["weekday"])
    w_te = weekday_cyclic(test_df["weekday"])

    b_tr = sparse.hstack((y_tr_oh, sparse.csr_matrix(w_tr), sparse.csr_matrix(d_tr)), format="csr")
    b_va = sparse.hstack((y_va_oh, sparse.csr_matrix(w_va), sparse.csr_matrix(d_va)), format="csr")
    b_te = sparse.hstack((y_te_oh, sparse.csr_matrix(w_te), sparse.csr_matrix(d_te)), format="csr")

    form_scaler = StandardScaler()
    f_tr = form_scaler.fit_transform(train_df[FORM_FEATURES].to_numpy(dtype=np.float64))
    f_va = form_scaler.transform(val_df[FORM_FEATURES].to_numpy(dtype=np.float64))
    f_te = form_scaler.transform(test_df[FORM_FEATURES].to_numpy(dtype=np.float64))

    tr_titles = [normalize_title(t) for t in train_df["title"]]
    va_titles = [normalize_title(t) for t in val_df["title"]]
    te_titles = [normalize_title(t) for t in test_df["title"]]

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 3),
        min_df=5,
        max_df=1.0,
        max_features=10000,
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=False,
        lowercase=False,
        dtype=np.float64,
    )
    tf_tr = vec.fit_transform(tr_titles)
    tf_va = vec.transform(va_titles)
    tf_te = vec.transform(te_titles)

    svd = TruncatedSVD(n_components=64, random_state=SEED)
    sv_tr = svd.fit_transform(tf_tr)
    sv_va = svd.transform(tf_va)
    sv_te = svd.transform(tf_te)

    f_tr_sp, f_va_sp, f_te_sp = sparse.csr_matrix(f_tr), sparse.csr_matrix(f_va), sparse.csr_matrix(f_te)
    i_tr_sp, i_va_sp, i_te_sp = sparse.csr_matrix(img_tr), sparse.csr_matrix(img_va), sparse.csr_matrix(img_te)

    linear = {
        "R2_form_only": (f_tr_sp, f_va_sp, f_te_sp),
        "B": (b_tr, b_va, b_te),
        "BT_form": (
            sparse.hstack((b_tr, f_tr_sp), format="csr"),
            sparse.hstack((b_va, f_va_sp), format="csr"),
            sparse.hstack((b_te, f_te_sp), format="csr"),
        ),
        "BT_tfidf": (
            sparse.hstack((b_tr, f_tr_sp, tf_tr), format="csr"),
            sparse.hstack((b_va, f_va_sp, tf_va), format="csr"),
            sparse.hstack((b_te, f_te_sp, tf_te), format="csr"),
        ),
        "BI": (
            sparse.hstack((b_tr, i_tr_sp), format="csr"),
            sparse.hstack((b_va, i_va_sp), format="csr"),
            sparse.hstack((b_te, i_te_sp), format="csr"),
        ),
        "BTI": (
            sparse.hstack((b_tr, f_tr_sp, tf_tr, i_tr_sp), format="csr"),
            sparse.hstack((b_va, f_va_sp, tf_va, i_va_sp), format="csr"),
            sparse.hstack((b_te, f_te_sp, tf_te, i_te_sp), format="csr"),
        ),
    }

    b_tr_d, b_va_d, b_te_d = b_tr.toarray(), b_va.toarray(), b_te.toarray()
    nonlinear = {
        "NL_B": (b_tr_d, b_va_d, b_te_d),
        "NL_BT": (
            np.hstack((b_tr_d, f_tr, sv_tr)),
            np.hstack((b_va_d, f_va, sv_va)),
            np.hstack((b_te_d, f_te, sv_te)),
        ),
        "NL_BI": (
            np.hstack((b_tr_d, img_tr)),
            np.hstack((b_va_d, img_va)),
            np.hstack((b_te_d, img_te)),
        ),
        "NL_BTI": (
            np.hstack((b_tr_d, f_tr, sv_tr, img_tr)),
            np.hstack((b_va_d, f_va, sv_va, img_va)),
            np.hstack((b_te_d, f_te, sv_te, img_te)),
        ),
    }
    return linear, nonlinear, vec, b_tr.shape[1] + f_tr.shape[1], svd


def fit_and_predict_task(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    img_tr: np.ndarray,
    img_va: np.ndarray,
    img_te: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    y_te: np.ndarray,
    tr_b: np.ndarray,
    va_b: np.ndarray,
    te_b: np.ndarray,
    include_all_models: bool = True,
):
    linear, nonlinear, vec, tfidf_offset, svd = build_features(
        train_df, val_df, test_df, img_tr, img_va, img_te
    )
    if not include_all_models:
        linear = {k: linear[k] for k in ("B", "BT_form", "BT_tfidf", "BI", "BTI")}
        nonlinear = {k: nonlinear[k] for k in ("NL_B", "NL_BTI")}

    reports = {}
    test_preds = {}
    bt_tfidf_model = None

    for name, (xtr, xva, xte) in linear.items():
        t0 = time.monotonic()
        clf = LogisticRegression(C=1.0, solver="lbfgs", fit_intercept=True, tol=1e-4, max_iter=1000)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(xtr, y_tr)
        if name == "BT_tfidf":
            bt_tfidf_model = clf
        s_tr = clf.decision_function(xtr)
        s_va = clf.decision_function(xva)
        s_te = clf.decision_function(xte)
        test_preds[name] = s_te
        reports[name] = {
            "fit_seconds": round(time.monotonic() - t0, 3),
            "features": int(xtr.shape[1]),
            "iterations": clf.n_iter_.tolist(),
            "warnings": [str(w.message) for w in caught],
            "train": evaluate_scores(y_tr, s_tr, tr_b),
            "validation": evaluate_scores(y_va, s_va, va_b),
            "test": evaluate_scores(y_te, s_te, te_b),
        }

    for name, (xtr, xva, xte) in nonlinear.items():
        t0 = time.monotonic()
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=SEED,
        )
        clf.fit(xtr, y_tr)
        s_tr = clf.predict_proba(xtr)[:, 1]
        s_va = clf.predict_proba(xva)[:, 1]
        s_te = clf.predict_proba(xte)[:, 1]
        test_preds[name] = s_te
        reports[name] = {
            "fit_seconds": round(time.monotonic() - t0, 3),
            "features": int(xtr.shape[1]),
            "n_iter": int(clf.n_iter_),
            "train": evaluate_scores(y_tr, s_tr, tr_b),
            "validation": evaluate_scores(y_va, s_va, va_b),
            "test": evaluate_scores(y_te, s_te, te_b),
        }

    return reports, test_preds, vec, bt_tfidf_model, tfidf_offset, svd


def main():
    parser = argparse.ArgumentParser(description="Final held-out test evaluation (run once).")
    parser.add_argument("--prepared", type=Path, default=Path("prepared"))
    parser.add_argument("--features", type=Path, default=Path("features_resnet18"))
    parser.add_argument("--output", type=Path, default=Path("final_test"))
    args = parser.parse_args()

    results_path = args.output / "results.json"
    if results_path.exists():
        raise FileExistsError("final_test/results.json already exists; refusing to rerun final test.")

    t0 = time.monotonic()
    train_raw = pd.read_csv(args.prepared / "train.csv.gz")
    val_raw = pd.read_csv(args.prepared / "validation.csv.gz")
    test_inputs = pd.read_csv(args.prepared / "test_inputs.csv.gz")

    cleaned = pd.read_csv(args.prepared / "youtube_cleaned.csv.gz")
    cleaned_map = cleaned.set_index("video_id")

    for col in ("publish_date", "duration_seconds", "title"):
        joined_vals = cleaned_map.loc[test_inputs["video_id"], col].values
        if not np.array_equal(test_inputs[col].values, joined_vals):
            raise ValueError(f"Test metadata mismatch on column {col}")

    outcome_cols = [
        "views",
        "engaged_views",
        "watch_time_hours",
        "avg_percentage_viewed",
        "impressions",
        "impressions_ctr_pct",
        "subscribers_gained",
        "subscribers_net",
        "likes",
        "dislikes",
        "comments",
    ]
    test_raw = test_inputs.copy()
    for col in outcome_cols:
        test_raw[col] = cleaned_map.loc[test_inputs["video_id"], col].values

    assert not (set(train_raw["video_id"]) & set(test_raw["video_id"]))
    assert not (set(val_raw["video_id"]) & set(test_raw["video_id"]))

    def filter_eligible(df: pd.DataFrame) -> pd.DataFrame:
        mask = (df["has_thumbnail"] == True) & (df["publish_date"] < MATURITY_CUTOFF)
        return df.loc[mask].reset_index(drop=True)

    train_df = filter_eligible(train_raw)
    val_df = filter_eligible(val_raw)
    test_df = filter_eligible(test_raw)

    img_features = np.load(args.features / "features_l2.npy", allow_pickle=False)
    img_ids = json.loads((args.features / "video_ids.json").read_text(encoding="utf-8"))
    id_to_idx = {vid: i for i, vid in enumerate(img_ids)}

    def get_img(df: pd.DataFrame) -> np.ndarray:
        return img_features[[id_to_idx[vid] for vid in df["video_id"]]].astype(np.float64)

    img_tr, img_va, img_te = get_img(train_df), get_img(val_df), get_img(test_df)

    tr_b = np.array([duration_bucket(s) for s in train_df["duration_seconds"]])
    va_b = np.array([duration_bucket(s) for s in val_df["duration_seconds"]])
    te_b = np.array([duration_bucket(s) for s in test_df["duration_seconds"]])

    q75_views = float(np.quantile(train_df["views"], 0.75))
    y_tr = (train_df["views"].to_numpy() > q75_views).astype(np.int64)
    y_va = (val_df["views"].to_numpy() > q75_views).astype(np.int64)
    y_te = (test_df["views"].to_numpy() > q75_views).astype(np.int64)

    primary_reports, primary_test_preds, vec, bt_model, tfidf_offset, svd = fit_and_predict_task(
        train_df, val_df, test_df, img_tr, img_va, img_te, y_tr, y_va, y_te, tr_b, va_b, te_b, True
    )

    primary_pairs = [
        ("R2_form_only", "B"),
        ("BT_form", "B"),
        ("BT_tfidf", "B"),
        ("BI", "B"),
        ("BTI", "BI"),
        ("BTI", "BT_tfidf"),
        ("NL_BT", "NL_B"),
        ("NL_BI", "NL_B"),
        ("NL_BTI", "NL_B"),
        ("NL_BTI", "BTI"),
    ]
    primary_boot = paired_bootstrap_ap(y_te, primary_test_preds, primary_pairs)

    vocab_tokens = vec.get_feature_names_out().tolist()
    weights = bt_model.coef_[0][tfidf_offset:]
    order = np.argsort(weights)
    top_ngrams = {
        "top_positive": [{"token": vocab_tokens[i], "coef": float(weights[i])} for i in order[-25:][::-1]],
        "top_negative": [{"token": vocab_tokens[i], "coef": float(weights[i])} for i in order[:25]],
    }

    funnel_results = {}

    q75_imp = float(np.quantile(train_df["impressions"], 0.75))
    funnel_specs = [
        (
            "impressions_q75",
            np.ones(len(train_df), dtype=bool),
            np.ones(len(val_df), dtype=bool),
            np.ones(len(test_df), dtype=bool),
            lambda d: (d["impressions"].to_numpy() > q75_imp).astype(np.int64),
        ),
        (
            "ctr_q75_imp1000",
            (train_df["impressions"] >= 1000).to_numpy(),
            (val_df["impressions"] >= 1000).to_numpy(),
            (test_df["impressions"] >= 1000).to_numpy(),
            None,
        ),
        (
            "subscribers_gained_q75",
            np.ones(len(train_df), dtype=bool),
            np.ones(len(val_df), dtype=bool),
            np.ones(len(test_df), dtype=bool),
            None,
        ),
    ]

    q75_ctr = float(np.quantile(train_df.loc[funnel_specs[1][1], "impressions_ctr_pct"], 0.75))
    q75_subs = float(np.quantile(train_df["subscribers_gained"], 0.75))

    def get_funnel_labels(name, tr_m, va_m, te_m):
        if name == "impressions_q75":
            return (
                (train_df.loc[tr_m, "impressions"].to_numpy() > q75_imp).astype(np.int64),
                (val_df.loc[va_m, "impressions"].to_numpy() > q75_imp).astype(np.int64),
                (test_df.loc[te_m, "impressions"].to_numpy() > q75_imp).astype(np.int64),
            )
        if name == "ctr_q75_imp1000":
            return (
                (train_df.loc[tr_m, "impressions_ctr_pct"].to_numpy() > q75_ctr).astype(np.int64),
                (val_df.loc[va_m, "impressions_ctr_pct"].to_numpy() > q75_ctr).astype(np.int64),
                (test_df.loc[te_m, "impressions_ctr_pct"].to_numpy() > q75_ctr).astype(np.int64),
            )
        return (
            (train_df.loc[tr_m, "subscribers_gained"].to_numpy() > q75_subs).astype(np.int64),
            (val_df.loc[va_m, "subscribers_gained"].to_numpy() > q75_subs).astype(np.int64),
            (test_df.loc[te_m, "subscribers_gained"].to_numpy() > q75_subs).astype(np.int64),
        )

    for fname, tr_m, va_m, te_m, _ in funnel_specs:
        fy_tr, fy_va, fy_te = get_funnel_labels(fname, tr_m, va_m, te_m)
        rep, tpreds, _, _, _, _ = fit_and_predict_task(
            train_df.loc[tr_m].reset_index(drop=True),
            val_df.loc[va_m].reset_index(drop=True),
            test_df.loc[te_m].reset_index(drop=True),
            img_tr[tr_m],
            img_va[va_m],
            img_te[te_m],
            fy_tr,
            fy_va,
            fy_te,
            tr_b[tr_m],
            va_b[va_m],
            te_b[te_m],
            False,
        )
        fboot = paired_bootstrap_ap(
            fy_te, tpreds, [("BT_tfidf", "B"), ("BI", "B"), ("BTI", "BI"), ("BTI", "BT_tfidf"), ("NL_BTI", "NL_B")]
        )
        funnel_results[fname] = {
            "test_rows": int(len(fy_te)),
            "test_pos_share": float(fy_te.mean()),
            "models": rep,
            "bootstrap": fboot,
        }

    tr_ret_m = ((train_df["views"] >= 200) & train_df["avg_percentage_viewed"].notna()).to_numpy()
    va_ret_m = ((val_df["views"] >= 200) & val_df["avg_percentage_viewed"].notna()).to_numpy()
    te_ret_m = ((test_df["views"] >= 200) & test_df["avg_percentage_viewed"].notna()).to_numpy()
    ret_q75 = {
        b: float(np.quantile(train_df.loc[tr_ret_m & (tr_b == b), "avg_percentage_viewed"], 0.75))
        for b in ("le_60s", "61_to_600s", "gt_600s")
    }
    fy_tr_ret = (
        train_df.loc[tr_ret_m, "avg_percentage_viewed"].to_numpy() > np.array([ret_q75[b] for b in tr_b[tr_ret_m]])
    ).astype(np.int64)
    fy_va_ret = (
        val_df.loc[va_ret_m, "avg_percentage_viewed"].to_numpy() > np.array([ret_q75[b] for b in va_b[va_ret_m]])
    ).astype(np.int64)
    fy_te_ret = (
        test_df.loc[te_ret_m, "avg_percentage_viewed"].to_numpy() > np.array([ret_q75[b] for b in te_b[te_ret_m]])
    ).astype(np.int64)
    rep_ret, tpreds_ret, _, _, _, _ = fit_and_predict_task(
        train_df.loc[tr_ret_m].reset_index(drop=True),
        val_df.loc[va_ret_m].reset_index(drop=True),
        test_df.loc[te_ret_m].reset_index(drop=True),
        img_tr[tr_ret_m],
        img_va[va_ret_m],
        img_te[te_ret_m],
        fy_tr_ret,
        fy_va_ret,
        fy_te_ret,
        tr_b[tr_ret_m],
        va_b[va_ret_m],
        te_b[te_ret_m],
        False,
    )
    funnel_results["retention_q75_by_duration"] = {
        "test_rows": int(len(fy_te_ret)),
        "test_pos_share": float(fy_te_ret.mean()),
        "models": rep_ret,
        "bootstrap": paired_bootstrap_ap(
            fy_te_ret, tpreds_ret, [("BT_tfidf", "B"), ("BI", "B"), ("BTI", "BI"), ("BTI", "BT_tfidf"), ("NL_BTI", "NL_B")]
        ),
    }

    tr_c_m = (train_df["views"] >= 200).to_numpy()
    va_c_m = (val_df["views"] >= 200).to_numpy()
    te_c_m = (test_df["views"] >= 200).to_numpy()
    tr_conv = 1000.0 * train_df.loc[tr_c_m, "subscribers_gained"].to_numpy() / train_df.loc[tr_c_m, "views"].to_numpy()
    va_conv = 1000.0 * val_df.loc[va_c_m, "subscribers_gained"].to_numpy() / val_df.loc[va_c_m, "views"].to_numpy()
    te_conv = 1000.0 * test_df.loc[te_c_m, "subscribers_gained"].to_numpy() / test_df.loc[te_c_m, "views"].to_numpy()
    q75_conv = float(np.quantile(tr_conv, 0.75))
    fy_tr_c = (tr_conv > q75_conv).astype(np.int64)
    fy_va_c = (va_conv > q75_conv).astype(np.int64)
    fy_te_c = (te_conv > q75_conv).astype(np.int64)
    rep_c, tpreds_c, _, _, _, _ = fit_and_predict_task(
        train_df.loc[tr_c_m].reset_index(drop=True),
        val_df.loc[va_c_m].reset_index(drop=True),
        test_df.loc[te_c_m].reset_index(drop=True),
        img_tr[tr_c_m],
        img_va[va_c_m],
        img_te[te_c_m],
        fy_tr_c,
        fy_va_c,
        fy_te_c,
        tr_b[tr_c_m],
        va_b[va_c_m],
        te_b[te_c_m],
        False,
    )
    funnel_results["subs_per_1k_views_q75"] = {
        "test_rows": int(len(fy_te_c)),
        "test_pos_share": float(fy_te_c.mean()),
        "models": rep_c,
        "bootstrap": paired_bootstrap_ap(
            fy_te_c, tpreds_c, [("BT_tfidf", "B"), ("BI", "B"), ("BTI", "BI"), ("BTI", "BT_tfidf"), ("NL_BTI", "NL_B")]
        ),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    pred_out = pd.DataFrame({"video_id": test_df["video_id"], "label": y_te})
    for name, scores in primary_test_preds.items():
        pred_out[f"{name}_score"] = scores
    pred_out.to_csv(args.output / "test_predictions.csv.gz", index=False, compression="gzip")

    (args.output / "title_coefficients.json").write_text(
        json.dumps(top_ngrams, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    final_summary = {
        "sklearn_version": sklearn.__version__,
        "inclusion_rule": f"has_thumbnail == True and publish_date < {MATURITY_CUTOFF}",
        "counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "primary_target": f"views > {q75_views}",
        "train_q75_views": q75_views,
        "constant_reference": {
            "train_ap": float(y_tr.mean()),
            "validation_ap": float(y_va.mean()),
            "test_ap": float(y_te.mean()),
        },
        "tfidf_vocab_size": int(len(vec.vocabulary_)),
        "svd_explained_variance_sum": float(svd.explained_variance_ratio_.sum()),
        "primary_models": primary_reports,
        "primary_bootstrap": primary_boot,
        "funnel_tasks": funnel_results,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }
    results_path.write_text(json.dumps(final_summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Final Test Population (has_thumbnail=True, publish_date < 2026-10-30) ===")
    print(f"Train={len(train_df)} (pos={y_tr.mean():.4f}) | Val={len(val_df)} (pos={y_va.mean():.4f}) | Test={len(test_df)} (pos={y_te.mean():.4f})")
    print(f"Train q75_views = {q75_views:.1f} | Constant Test AP = {y_te.mean():.4f}\n")

    print("=== Primary Task: Test Set Results (views > train_q75) ===")
    print(f"{'Model':<14} {'Feat':>6} {'Train AP':>9} {'Val AP':>9} {'Test AP':>9} {'Test AUC':>9} {'Shorts AP':>10} {'Long>10m AP':>12}")
    print("-" * 86)
    for name, r in primary_reports.items():
        sh = r["test"]["by_duration"]["le_60s"]["ap"]
        lg = r["test"]["by_duration"]["gt_600s"]["ap"]
        print(
            f"{name:<14} {r['features']:>6} {r['train']['ap']:>9.4f} {r['validation']['ap']:>9.4f} "
            f"{r['test']['ap']:>9.4f} {r['test']['roc_auc']:>9.4f} "
            f"{(f'{sh:.4f}' if sh is not None else 'n/a'):>10} {(f'{lg:.4f}' if lg is not None else 'n/a'):>12}"
        )

    print("\n=== Primary Task: Test Paired Bootstrap AP Differences (1000 reps) ===")
    print(f"{'Comparison':<22} {'Test Delta':>11} {'95% Interval':>24}")
    print("-" * 59)
    for key, val in primary_boot["comparisons"].items():
        lo, hi = val["interval_95"]
        print(f"{key:<22} {val['point']:>+11.4f} [{lo:>+9.4f}, {hi:>+9.4f}]")

    print("\n=== Secondary Funnel Tasks: Test AP Summary ===")
    print(f"{'Task':<26} {'TestPos':>7} {'B':>7} {'BT_f':>7} {'BT_tf':>7} {'BI':>7} {'BTI':>7} {'NL_B':>7} {'NL_BTI':>7} | {'BT_tf-B Test CI':>21}")
    print("-" * 116)
    for tname, tr in funnel_results.items():
        m = tr["models"]
        lo, hi = tr["bootstrap"]["comparisons"]["BT_tfidf_minus_B"]["interval_95"]
        print(
            f"{tname:<26} {tr['test_pos_share']:>7.4f} "
            f"{m['B']['test']['ap']:>7.4f} {m['BT_form']['test']['ap']:>7.4f} {m['BT_tfidf']['test']['ap']:>7.4f} "
            f"{m['BI']['test']['ap']:>7.4f} {m['BTI']['test']['ap']:>7.4f} "
            f"{m['NL_B']['test']['ap']:>7.4f} {m['NL_BTI']['test']['ap']:>7.4f} | "
            f"[{lo:>+7.4f}, {hi:>+7.4f}]"
        )


if __name__ == "__main__":
    main()