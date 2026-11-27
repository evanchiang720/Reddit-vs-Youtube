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

    summary = {}
    for a, b in pairs:
        key = f"{a}_minus_{b}"
        point = float(average_precision_score(y_true, preds[a]) - average_precision_score(y_true, preds[b]))
        ci = np.percentile(deltas[key], [2.5, 97.5], method="linear").tolist() if valid_count > 0 else None
        summary[key] = {
            "point": point,
            "interval_95": ci,
        }

    return {
        "replicates": replicates,
        "valid": valid_count,
        "invalid": invalid_count,
        "seed": seed,
        "comparisons": summary,
    }


def fit_logistic(x_train, y_train, x_val) -> tuple[np.ndarray, np.ndarray, dict]:
    t0 = time.monotonic()
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        fit_intercept=True,
        class_weight=None,
        tol=1e-4,
        max_iter=1000,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x_train, y_train)
    return (
        model.decision_function(x_train),
        model.decision_function(x_val),
        {
            "fit_seconds": round(time.monotonic() - t0, 3),
            "iterations": model.n_iter_.tolist(),
            "warnings": [str(w.message) for w in caught],
            "features": int(x_train.shape[1]),
        },
    )


def fit_hgb(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    t0 = time.monotonic()
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=SEED,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x_train, y_train)
    return (
        model.predict_proba(x_train)[:, 1],
        model.predict_proba(x_val)[:, 1],
        {
            "fit_seconds": round(time.monotonic() - t0, 3),
            "n_iter": int(model.n_iter_),
            "warnings": [str(w.message) for w in caught],
            "features": int(x_train.shape[1]),
        },
    )


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate YouTube models on train/validation only.")
    parser.add_argument("--prepared", type=Path, default=Path("prepared"))
    parser.add_argument("--features", type=Path, default=Path("features_resnet18"))
    parser.add_argument("--output", type=Path, default=Path("round1_val"))
    args = parser.parse_args()

    train_df = pd.read_csv(args.prepared / "train.csv.gz")
    val_df = pd.read_csv(args.prepared / "validation.csv.gz")

    train_df = train_df[train_df["has_thumbnail"] == True].reset_index(drop=True)
    val_df = val_df[val_df["has_thumbnail"] == True].reset_index(drop=True)

    img_features = np.load(args.features / "features_l2.npy", allow_pickle=False)
    img_ids = json.loads((args.features / "video_ids.json").read_text(encoding="utf-8"))
    id_to_idx = {vid: i for i, vid in enumerate(img_ids)}

    img_train = img_features[[id_to_idx[vid] for vid in train_df["video_id"]]].astype(np.float64)
    img_val = img_features[[id_to_idx[vid] for vid in val_df["video_id"]]].astype(np.float64)

    q75_views = float(np.quantile(train_df["views"], 0.75))
    y_train = (train_df["views"].to_numpy() > q75_views).astype(np.int64)
    y_val = (val_df["views"].to_numpy() > q75_views).astype(np.int64)

    train_buckets = np.array([duration_bucket(s) for s in train_df["duration_seconds"]])
    val_buckets = np.array([duration_bucket(s) for s in val_df["duration_seconds"]])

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

    linear_matrices = {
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

    b_tr_dense = b_tr.toarray()
    b_va_dense = b_va.toarray()
    nl_matrices = {
        "NL_B": (b_tr_dense, b_va_dense),
        "NL_BT": (np.hstack((b_tr_dense, form_tr, svd_tr)), np.hstack((b_va_dense, form_va, svd_va))),
        "NL_BI": (np.hstack((b_tr_dense, img_train)), np.hstack((b_va_dense, img_val))),
        "NL_BTI": (np.hstack((b_tr_dense, form_tr, svd_tr, img_train)), np.hstack((b_va_dense, form_va, svd_va, img_val))),
    }

    reports = {}
    val_preds = {}

    for name, (xtr, xva) in linear_matrices.items():
        s_tr, s_va, info = fit_logistic(xtr, y_train, xva)
        val_preds[name] = s_va
        reports[name] = {
            "type": "linear_logistic",
            "fit": info,
            "train": evaluate_scores(y_train, s_tr, train_buckets),
            "validation": evaluate_scores(y_val, s_va, val_buckets),
        }

    for name, (xtr, xva) in nl_matrices.items():
        s_tr, s_va, info = fit_hgb(xtr, y_train, xva)
        val_preds[name] = s_va
        reports[name] = {
            "type": "hist_gradient_boosting",
            "fit": info,
            "train": evaluate_scores(y_train, s_tr, train_buckets),
            "validation": evaluate_scores(y_val, s_va, val_buckets),
        }

    comparisons = [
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
    bootstrap = paired_bootstrap_ap(y_val, val_preds, comparisons)

    args.output.mkdir(parents=True, exist_ok=True)
    pred_out = pd.DataFrame({"video_id": val_df["video_id"], "label": y_val})
    for name, scores in val_preds.items():
        pred_out[f"{name}_score"] = scores
    pred_out.to_csv(args.output / "validation_predictions.csv.gz", index=False, compression="gzip")

    summary = {
        "sklearn_version": sklearn.__version__,
        "population": "has_thumbnail == True; train and validation only",
        "target": f"views > {q75_views}",
        "train_q75_views": q75_views,
        "constant_reference": {
            "train_ap": float(y_train.mean()),
            "validation_ap": float(y_val.mean()),
        },
        "tfidf_vocab_size": int(len(vec.vocabulary_)),
        "svd_explained_variance_sum": float(svd.explained_variance_ratio_.sum()),
        "models": reports,
        "bootstrap": bootstrap,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Validation Summary (Target: views > train_q75) ===")
    print(f"Train rows={len(y_train)} (pos={y_train.mean():.4f}) | Val rows={len(y_val)} (pos={y_val.mean():.4f})")
    print(f"Constant-score Val AP = {y_val.mean():.4f}\n")
    print(f"{'Model':<12} {'Features':>8} {'Train AP':>10} {'Val AP':>10} {'Val AUC':>10} {'Shorts AP':>10} {'Long>10m AP':>12}")
    print("-" * 78)
    for name, r in reports.items():
        tr_ap = r["train"]["ap"]
        va_ap = r["validation"]["ap"]
        va_auc = r["validation"]["roc_auc"]
        sh_ap = r["validation"]["by_duration"]["le_60s"]["ap"]
        lg_ap = r["validation"]["by_duration"]["gt_600s"]["ap"]
        sh_str = f"{sh_ap:.4f}" if sh_ap is not None else "n/a"
        lg_str = f"{lg_ap:.4f}" if lg_ap is not None else "n/a"
        print(f"{name:<12} {r['fit']['features']:>8} {tr_ap:>10.4f} {va_ap:>10.4f} {va_auc:>10.4f} {sh_str:>10} {lg_str:>12}")

    print("\n=== Paired Bootstrap AP Differences (Validation, 1000 reps) ===")
    print(f"{'Comparison':<22} {'Delta AP':>10} {'95% Interval':>24}")
    print("-" * 58)
    for key, val in bootstrap["comparisons"].items():
        lo, hi = val["interval_95"]
        print(f"{key:<22} {val['point']:>+10.4f} [{lo:>+9.4f}, {hi:>+9.4f}]")


if __name__ == "__main__":
    main()