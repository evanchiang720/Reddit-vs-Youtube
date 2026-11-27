import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def main():
    preds = pd.read_csv("final_test/test_predictions.csv.gz")
    cleaned = pd.read_csv(
        "prepared/youtube_cleaned.csv.gz",
        usecols=["video_id", "title", "publish_date", "duration_seconds", "views"],
    ).set_index("video_id")

    y_true = preds["label"].to_numpy(dtype=np.int64)

    model_specs = [
        ("R2_form_only", 0.0),
        ("B", 0.0),
        ("BT_form", 0.0),
        ("BI", 0.0),
        ("BT_tfidf", 0.0),
        ("BTI", 0.0),
        ("NL_B", 0.5),
        ("NL_BT", 0.5),
        ("NL_BI", 0.5),
        ("NL_BTI", 0.5),
    ]

    report = {}
    print("\n=== Final Test Binary Classification Metrics (Fixed Default Threshold: score>=0 / prob>=0.5) ===")
    print(f"Test N={len(y_true)} | Positives={int(y_true.sum())} ({y_true.mean():.2%}) | Always-0 Accuracy={(1 - y_true.mean()):.4f}\n")
    print(f"{'Model':<14} {'Acc':>7} {'BalAcc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} | {'TN':>5} {'FP':>5} {'FN':>5} {'TP':>5}")
    print("-" * 78)

    for name, thresh in model_specs:
        scores = preds[f"{name}_score"].to_numpy(dtype=np.float64)
        y_pred = (scores >= thresh).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        acc = float(accuracy_score(y_true, y_pred))
        bal = float(balanced_accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        report[name] = {
            "threshold": thresh,
            "accuracy": acc,
            "balanced_accuracy": bal,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
        print(f"{name:<14} {acc:>7.4f} {bal:>7.4f} {prec:>7.4f} {rec:>7.4f} {f1:>7.4f} | {tn:>5} {fp:>5} {fn:>5} {tp:>5}")

    # Deterministic illustrative cases for BTI (mirrors Reddit cases-v2 selection)
    cases = {"true_positive": [], "false_negative": [], "true_negative": [], "false_positive": []}
    order = sorted(
        range(len(preds)),
        key=lambda i: int(hashlib.sha256(("cases-yt|" + str(preds.loc[i, "video_id"])).encode("ascii")).hexdigest(), 16),
    )
    for i in order:
        vid = str(preds.loc[i, "video_id"])
        truth = int(y_true[i])
        bti_score = float(preds.loc[i, "BTI_score"])
        b_score = float(preds.loc[i, "B_score"])
        pred_cls = int(bti_score >= 0.0)
        cat = ("true_positive" if pred_cls else "false_negative") if truth else ("false_positive" if pred_cls else "true_negative")
        if len(cases[cat]) < 2:
            meta = cleaned.loc[vid]
            cases[cat].append({
                "video_id": vid,
                "publish_date": str(meta["publish_date"]),
                "duration_seconds": int(meta["duration_seconds"]),
                "views": int(meta["views"]),
                "title": str(meta["title"]),
                "label": truth,
                "B_score": b_score,
                "BTI_score": bti_score,
            })

    Path("final_test/binary_metrics_default_threshold.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    Path("final_test/cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()