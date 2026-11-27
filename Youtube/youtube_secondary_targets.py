import argparse
import json
from pathlib import Path
import time
import unicodedata
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 20261124
REPLICATES = 1000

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

    for _ in range(replicates):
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
    return {"valid_replicates": valid_count, "comparisons": out}


def build_feature_blocks(train_df: pd.DataFrame, val_df: pd.DataFrame, img_train: np.ndarray, img_val: np.ndarray):
    year_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
    year_tr = year_enc.fit_transform(train_df[["year"]])
    year_va = year_enc.transform(val_df[["year"]])

    dur_scaler = StandardScaler()
    dur_tr = dur_scaler.fit_transform(np.log1p(train_df[["duration_seconds"]].to_numpy(dtype=np.float64)))
    dur_va = dur_scaler.transform(np.log1p(val_df[["duration_seconds"]].to_numpy(dtype=np.float64)))

    wk_tr = weekday_cyclic(train_df["weekday"])
    wk_va = weekday_cyclic(val_df["weekday"])

    b_tr = sparse.hstack((year_tr, sparse.csr_matrix(wk_tr), sparse.csr_matrix(dur_tr)), format="csr")
    b_va = sparse.hstack((year_va, sparse.csr_matrix(wk_va), sparse.csr_matrix(dur_va)), format="csr")

    form_scaler = StandardScaler()
    form_tr = form_scaler.fit_transform(train_df[FORM_FEATURES].to_numpy(dtype=np.float64))
    form_va = form_scaler.transform(val_df[FORM_FEATURES].to_numpy(dtype=np.float64))

    train_titles = [normalize_title(t) for t in train_df["title"]]
    val_titles = [normalize_title(t) for t in val_df["title"]]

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
    tfidf_tr = vec.fit_transform(train_titles)
    tfidf_va = vec.transform(val_titles)

    svd = TruncatedSVD(n_components=64, random_state=SEED)
    svd_tr = svd.fit_transform(tfidf_tr)
    svd_va = svd.transform(tfidf_va)

    img_tr_sp = sparse.csr_matrix(img_train)
    img_va_sp = sparse.csr_matrix(img_val)
    form_tr_sp = sparse.csr_matrix(form_tr)
    form_va_sp = sparse.csr_matrix(form_va)

    linear = {
        "B": (b_tr, b_va),
        "BT_form": (sparse.hstack((b_tr, form_tr_sp), format="csr"), sparse.hstack((b_va, form_va_sp), format="csr")),
        "BT_tfidf": (
            sparse.hstack((b_tr, form_tr_sp, tfidf_tr), format="csr"),
            sparse.hstack((b_va, form_va_sp, tfidf_va), format="csr"),
        ),
        "BI": (sparse.hstack((b_tr, img_tr_sp), format="csr"), sparse.hstack((b_va, img_va_sp), format="csr")),
        "BTI": (
            sparse.hstack((b_tr, form_tr_sp, tfidf_tr, img_tr_sp), format="csr"),
            sparse.hstack((b_va, form_va_sp, tfidf_va, img_va_sp), format="csr"),
        ),
    }

    b_tr_d = b_tr.toarray()
    b_va_d = b_va.toarray()
    nonlinear = {
        "NL_B": (b_tr_d, b_va_d),
        "NL_BTI": (np.hstack((b_tr_d, form_tr, svd_tr, img_train)), np.hstack((b_va_d, form_va, svd_va, img_val))),
    }
    return linear, nonlinear, vec, b_tr.shape[1] + form_tr.shape[1]


def run_task(
    task_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    img_train: np.ndarray,
    img_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict, dict]:
    linear, nonlinear, vec, tfidf_offset = build_feature_blocks(train_df, val_df, img_train, img_val)
    models_out = {}
    val_preds = {}
    bt_tfidf_model = None

    for name, (xtr, xva) in linear.items():
        clf = LogisticRegression(C=1.0, solver="lbfgs", fit_intercept=True, tol=1e-4, max_iter=1000)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            clf.fit(xtr, y_train)
        if name == "BT_tfidf":
            bt_tfidf_model = clf
        s_tr = clf.decision_function(xtr)
        s_va = clf.decision_function(xva)
        val_preds[name] = s_va
        models_out[name] = {
            "train_ap": float(average_precision_score(y_train, s_tr)),
            "val_ap": float(average_precision_score(y_val, s_va)),
            "val_auc": float(roc_auc_score(y_val, s_va)),
        }

    for name, (xtr, xva) in nonlinear.items():
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=SEED,
        )
        clf.fit(xtr, y_train)
        s_tr = clf.predict_proba(xtr)[:, 1]
        s_va = clf.predict_proba(xva)[:, 1]
        val_preds[name] = s_va
        models_out[name] = {
            "train_ap": float(average_precision_score(y_train, s_tr)),
            "val_ap": float(average_precision_score(y_val, s_va)),
            "val_auc": float(roc_auc_score(y_val, s_va)),
        }

    boot = paired_bootstrap_ap(
        y_val,
        val_preds,
        [("BT_tfidf", "B"), ("BI", "B"), ("BTI", "BI"), ("BTI", "BT_tfidf"), ("NL_BTI", "NL_B")],
    )

    vocab_tokens = vec.get_feature_names_out().tolist()
    weights = bt_tfidf_model.coef_[0][tfidf_offset:]
    order = np.argsort(weights)
    top_ngrams = {
        "top_positive": [{"token": vocab_tokens[i], "coef": float(weights[i])} for i in order[-20:][::-1]],
        "top_negative": [{"token": vocab_tokens[i], "coef": float(weights[i])} for i in order[:20]],
    }

    task_result = {
        "task": task_name,
        "train_rows": int(len(y_train)),
        "train_pos_share": float(y_train.mean()),
        "val_rows": int(len(y_val)),
        "val_pos_share": float(y_val.mean()),
        "models": models_out,
        "bootstrap": boot,
    }
    return task_result, top_ngrams


def main():
    parser = argparse.ArgumentParser(description="Run YouTube funnel secondary targets on train/validation.")
    parser.add_argument("--prepared", type=Path, default=Path("prepared"))
    parser.add_argument("--features", type=Path, default=Path("features_resnet18"))
    parser.add_argument("--output", type=Path, default=Path("round2_funnel"))
    args = parser.parse_args()

    t0 = time.monotonic()
    train_df = pd.read_csv(args.prepared / "train.csv.gz")
    val_df = pd.read_csv(args.prepared / "validation.csv.gz")

    train_df = train_df[train_df["has_thumbnail"] == True].reset_index(drop=True)
    val_df = val_df[val_df["has_thumbnail"] == True].reset_index(drop=True)

    img_features = np.load(args.features / "features_l2.npy", allow_pickle=False)
    img_ids = json.loads((args.features / "video_ids.json").read_text(encoding="utf-8"))
    id_to_idx = {vid: i for i, vid in enumerate(img_ids)}

    img_train_all = img_features[[id_to_idx[vid] for vid in train_df["video_id"]]].astype(np.float64)
    img_val_all = img_features[[id_to_idx[vid] for vid in val_df["video_id"]]].astype(np.float64)

    q75_views = float(np.quantile(train_df["views"], 0.75))
    recent_tr = train_df["publish_date"] >= "2026-10-30"
    recent_va = val_df["publish_date"] >= "2026-10-30"
    recency_check = {
        "cutoff_date": "2026-10-30",
        "train_recent_count": int(recent_tr.sum()),
        "train_recent_hot_share": float((train_df.loc[recent_tr, "views"] > q75_views).mean()) if recent_tr.any() else None,
        "train_older_hot_share": float((train_df.loc[~recent_tr, "views"] > q75_views).mean()),
        "val_recent_count": int(recent_va.sum()),
        "val_recent_hot_share": float((val_df.loc[recent_va, "views"] > q75_views).mean()) if recent_va.any() else None,
        "val_older_hot_share": float((val_df.loc[~recent_va, "views"] > q75_views).mean()),
    }

    all_results = {"recency_check": recency_check, "tasks": {}}
    all_ngrams = {}

    tasks_spec = []

    q75_imp = float(np.quantile(train_df["impressions"], 0.75))
    tasks_spec.append((
        "impressions_q75",
        np.ones(len(train_df), dtype=bool),
        np.ones(len(val_df), dtype=bool),
        lambda d: (d["impressions"].to_numpy() > q75_imp).astype(np.int64),
    ))

    tr_ctr_mask = (train_df["impressions"] >= 1000).to_numpy()
    va_ctr_mask = (val_df["impressions"] >= 1000).to_numpy()
    q75_ctr = float(np.quantile(train_df.loc[tr_ctr_mask, "impressions_ctr_pct"], 0.75))
    tasks_spec.append((
        "ctr_q75_imp1000",
        tr_ctr_mask,
        va_ctr_mask,
        lambda d: (d["impressions_ctr_pct"].to_numpy() > q75_ctr).astype(np.int64),
    ))

    tr_ret_mask = ((train_df["views"] >= 200) & train_df["avg_percentage_viewed"].notna()).to_numpy()
    va_ret_mask = ((val_df["views"] >= 200) & val_df["avg_percentage_viewed"].notna()).to_numpy()
    tr_buckets = np.array([duration_bucket(s) for s in train_df["duration_seconds"]])
    va_buckets = np.array([duration_bucket(s) for s in val_df["duration_seconds"]])
    bucket_q75 = {
        b: float(np.quantile(train_df.loc[tr_ret_mask & (tr_buckets == b), "avg_percentage_viewed"], 0.75))
        for b in ("le_60s", "61_to_600s", "gt_600s")
    }
    tr_ret_thresh = np.array([bucket_q75[b] for b in tr_buckets[tr_ret_mask]])
    va_ret_thresh = np.array([bucket_q75[b] for b in va_buckets[va_ret_mask]])

    q75_subs = float(np.quantile(train_df["subscribers_gained"], 0.75))
    tasks_spec.append((
        "subscribers_gained_q75",
        np.ones(len(train_df), dtype=bool),
        np.ones(len(val_df), dtype=bool),
        lambda d: (d["subscribers_gained"].to_numpy() > q75_subs).astype(np.int64),
    ))

    tr_conv_mask = (train_df["views"] >= 200).to_numpy()
    va_conv_mask = (val_df["views"] >= 200).to_numpy()
    tr_conv = 1000.0 * train_df.loc[tr_conv_mask, "subscribers_gained"].to_numpy() / train_df.loc[tr_conv_mask, "views"].to_numpy()
    q75_conv = float(np.quantile(tr_conv, 0.75))

    for task_name, tr_m, va_m, label_fn in tasks_spec:
        y_tr = label_fn(train_df.loc[tr_m])
        y_va = label_fn(val_df.loc[va_m])
        res, ngrams = run_task(
            task_name,
            train_df.loc[tr_m].reset_index(drop=True),
            val_df.loc[va_m].reset_index(drop=True),
            img_train_all[tr_m],
            img_val_all[va_m],
            y_tr,
            y_va,
        )
        all_results["tasks"][task_name] = res
        all_ngrams[task_name] = ngrams

    y_tr_ret = (train_df.loc[tr_ret_mask, "avg_percentage_viewed"].to_numpy() > tr_ret_thresh).astype(np.int64)
    y_va_ret = (val_df.loc[va_ret_mask, "avg_percentage_viewed"].to_numpy() > va_ret_thresh).astype(np.int64)
    res_ret, ngrams_ret = run_task(
        "retention_q75_by_duration",
        train_df.loc[tr_ret_mask].reset_index(drop=True),
        val_df.loc[va_ret_mask].reset_index(drop=True),
        img_train_all[tr_ret_mask],
        img_val_all[va_ret_mask],
        y_tr_ret,
        y_va_ret,
    )
    res_ret["bucket_q75_thresholds"] = bucket_q75
    all_results["tasks"]["retention_q75_by_duration"] = res_ret
    all_ngrams["retention_q75_by_duration"] = ngrams_ret

    y_tr_conv = (tr_conv > q75_conv).astype(np.int64)
    va_conv = 1000.0 * val_df.loc[va_conv_mask, "subscribers_gained"].to_numpy() / val_df.loc[va_conv_mask, "views"].to_numpy()
    y_va_conv = (va_conv > q75_conv).astype(np.int64)
    res_conv, ngrams_conv = run_task(
        "subs_per_1k_views_q75",
        train_df.loc[tr_conv_mask].reset_index(drop=True),
        val_df.loc[va_conv_mask].reset_index(drop=True),
        img_train_all[tr_conv_mask],
        img_val_all[va_conv_mask],
        y_tr_conv,
        y_va_conv,
    )
    res_conv["train_q75_subs_per_1k"] = q75_conv
    all_results["tasks"]["subs_per_1k_views_q75"] = res_conv
    all_ngrams["subs_per_1k_views_q75"] = ngrams_conv

    all_results["wall_seconds"] = round(time.monotonic() - t0, 3)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    (args.output / "top_title_ngrams.json").write_text(
        json.dumps(all_ngrams, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== Recent Upload Check (publish_date >= 2026-10-30) ===")
    print(json.dumps(recency_check, indent=2))

    print("\n=== YouTube Funnel Validation AP Summary ===")
    print(f"{'Task':<26} {'ValPos':>7} {'B':>7} {'BT_f':>7} {'BT_tf':>7} {'BI':>7} {'BTI':>7} {'NL_B':>7} {'NL_BTI':>7} | {'BT_tf-B CI':>21}")
    print("-" * 116)
    for tname, tr in all_results["tasks"].items():
        m = tr["models"]
        ci = tr["bootstrap"]["comparisons"]["BT_tfidf_minus_B"]
        lo, hi = ci["interval_95"]
        print(
            f"{tname:<26} {tr['val_pos_share']:>7.4f} "
            f"{m['B']['val_ap']:>7.4f} {m['BT_form']['val_ap']:>7.4f} {m['BT_tfidf']['val_ap']:>7.4f} "
            f"{m['BI']['val_ap']:>7.4f} {m['BTI']['val_ap']:>7.4f} "
            f"{m['NL_B']['val_ap']:>7.4f} {m['NL_BTI']['val_ap']:>7.4f} | "
            f"[{lo:>+7.4f}, {hi:>+7.4f}]"
        )


if __name__ == "__main__":
    main()