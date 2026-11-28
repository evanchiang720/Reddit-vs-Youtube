"""Remove the initial title tag in one frozen, validation-only LR ablation."""

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import unicodedata
import warnings

sys.dont_write_bytecode = True
import joblib
import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
A2 = ROOT.parent
OLD = A2 / "youtube_tag_control_20261127"
SOURCES = {s: A2 / "transfer_r2_20261127/inputs/Youtube/prepared" / (s + ".csv.gz") for s in ("train", "validation")}
ALLOWED = set(SOURCES.values()) | {OLD / (s + tail) for s in SOURCES
    for tail in ("_B_tag.npz", "_predictions.csv.gz", "_metadata.csv.gz")} | {OLD / "bootstrap.npz"}
PATTERN = re.compile(r"^(?:【([^【】\[\]「」]{1,45})】|\[([^【】\[\]「」]{1,45})\]|「([^【】\[\]「」]{1,45})」)")
READS = set()
NAMES = ("B_tag", "BT_tag", "BT_residual")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def guard(event, args):
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise PermissionError("network and subprocess access disabled")
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR)))
        if writing:
            require(path.is_relative_to(ROOT), "write outside new experiment directory")
        elif path.suffix.lower() in (".csv", ".gz", ".npy", ".npz", ".joblib"):
            require(path in ALLOWED or path.is_relative_to(ROOT), "blocked dataset: " + str(path))
            READS.add(str(path))


sys.addaudithook(guard)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def residual(text):
    # preserve case for form features and use the original match span for removal
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    match = PATTERN.match(text)
    if match and next(x for x in match.groups() if x is not None).strip():
        return text[match.end():].strip(), True
    return text, False


def forms(text):
    compact = "".join(c for c in unicodedata.normalize("NFKC", text) if not c.isspace())
    kinds = [unicodedata.category(c) for c in compact]
    denominator = max(len(compact), 1)
    return (math.log1p(len(compact)), kinds.count("Nd") / denominator,
            sum(c.startswith("P") for c in kinds) / denominator,
            int("?" in compact), int("!" in compact), int("..." in compact),
            int(any(c in ("Ps", "Pe") for c in kinds)))


def metrics(y, scores):
    if not len(y) or np.unique(y).size < 2:
        return {"AP": None, "AUC": None}
    return {"AP": float(average_precision_score(y, scores)), "AUC": float(roc_auc_score(y, scores))}


def main():
    started = time.monotonic()
    plan_path = ROOT / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    require(plan["status"] == "frozen" and plan["classifier_fit_limit"] == 1, "plan/fit authorization mismatch")
    require(plan["bootstrap"] == {"replicates": 1000, "seed": 20261124}, "bootstrap config mismatch")
    require(plan["budgets"] == {"fit_seconds_soft": 600, "total_seconds_soft": 7200}, "budget mismatch")
    environment = {"python": sys.version.split()[0], "unicode": unicodedata.unidata_version,
        "sklearn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__}
    require(environment == {"python": "3.12.15", "unicode": "15.0.0", "sklearn": "1.9.1",
        "numpy": "2.5.3", "scipy": "1.18.1"}, "runtime mismatch")
    declared = {A2 / key: value for key, value in plan["input_sha256"].items()}
    require(set(declared) == ALLOWED, "input whitelist fingerprint mismatch")
    frozen = {**{A2 / key: value for key, value in plan["protected_sha256"].items()}, **declared,
              plan_path: sha(plan_path), Path(__file__).resolve(): plan["script_sha256"]}

    def fingerprints():
        result = {str(path.relative_to(A2)): sha(path) for path in frozen}
        require(all(result[str(path.relative_to(A2))] == value for path, value in frozen.items()), "frozen fingerprint changed")
        return result

    def checkpoint():
        require(time.monotonic() - started <= 7200, "total soft budget exceeded; do not retry")

    before = fingerprints()
    json_new(ROOT / "run_started.json", {"started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()})
    json_new(ROOT / "fingerprints_before.json", before)
    rows, ids, labels, texts, form_texts, removed, groups, old_scores, matrices = {}, {}, {}, {}, {}, {}, {}, {}, {}
    for s, count, positive, n_removed, unique in (("train", 4482, 1121, 3635, 4425), ("validation", 930, 210, 746, 928)):
        rows[s] = [r for r in read_rows(SOURCES[s]) if r["has_thumbnail"].strip().lower() in ("1", "1.0", "true")
                   and r["publish_date"] < "2026-10-30"]
        ids[s] = [r["video_id"] for r in rows[s]]
        labels[s] = np.array([float(r["views"]) > 4094 for r in rows[s]], dtype=np.int8)
        require(len(ids[s]) == count and len(set(ids[s])) == count and int(labels[s].sum()) == positive, s + " cohort mismatch")
        pairs = [residual(r["title"]) for r in rows[s]]
        form_texts[s] = [p[0] for p in pairs]
        texts[s] = [normalize(p[0]) for p in pairs]
        removed[s] = [p[1] for p in pairs]
        require(sum(removed[s]) == n_removed and not any(t == "" for t in texts[s]) and len(set(texts[s])) == unique,
                s + " residual audit mismatch")
        meta = read_rows(OLD / (s + "_metadata.csv.gz"))
        pred = read_rows(OLD / (s + "_predictions.csv.gz"))
        require([r["video_id"] for r in meta] == ids[s] == [r["video_id"] for r in pred], s + " saved ID order mismatch")
        require([int(r["label"]) for r in meta] == labels[s].tolist() == [int(r["label"]) for r in pred], "saved labels mismatch")
        require([r["normalized_title"] for r in meta] == [normalize(r["title"]) for r in rows[s]], "saved titles mismatch")
        groups[s] = ["FREQUENT" if r["mapped_group"].startswith("F") else r["mapped_group"] for r in meta]
        require(set(groups[s]) == {"FREQUENT", "OTHER", "NO_TAG"}, "unknown tag stratum")
        old_scores[s] = np.array([[float(r[n + "_score"]) for n in NAMES[:2]] for r in pred], dtype=np.float64)
        require(np.isfinite(old_scores[s]).all(), "invalid saved scores")
        matrices[s] = sparse.load_npz(OLD / (s + "_B_tag.npz"))
        require(sparse.isspmatrix_csr(matrices[s]) and matrices[s].shape == (count, 40) and np.isfinite(matrices[s].data).all(), "invalid saved B_tag CSR")
    require(not set(ids["train"]) & set(ids["validation"]), "video split overlap")
    train_texts = set(texts["train"])
    overlap = np.array([t in train_texts for t in texts["validation"]], dtype=bool)
    require(int(overlap.sum()) == 22 and int((~overlap).sum()) == 908, "residual overlap changed")
    json_new(ROOT / "residual_audit.json", {"environment": environment,
        "counts": {s: len(rr) for s, rr in rows.items()}, "removed": {s: sum(v) for s, v in removed.items()},
        "empty": {s: sum(t == "" for t in v) for s, v in texts.items()}, "unique": {s: len(set(v)) for s, v in texts.items()},
        "validation_overlap_train": 22, "nonoverlap_validation_n": 908,
        "overlap_validation_ids": [i for i, flag in zip(ids["validation"], overlap) if flag],
        "nonoverlap_validation_ids": [i for i, flag in zip(ids["validation"], overlap) if not flag]})
    np.save(ROOT / "validation_nonoverlap_mask.npy", ~overlap, allow_pickle=False)
    checkpoint()
    form = {s: np.array([forms(t) for t in tt], dtype=np.float64) for s, tt in form_texts.items()}
    scaler = StandardScaler()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5, max_df=1.0,
        max_features=10000, norm="l2", use_idf=True, smooth_idf=True, lowercase=False, dtype=np.float64, sublinear_tf=False)
    scaler.fit(form["train"])
    vectorizer.fit(texts["train"])
    for s in SOURCES:
        matrices[s] = sparse.hstack([matrices[s], sparse.csr_matrix(scaler.transform(form[s])), vectorizer.transform(texts[s])], format="csr")
        require(np.isfinite(matrices[s].data).all(), "nonfinite design")
        sparse.save_npz(ROOT / (s + "_BT_residual.npz"), matrices[s])
        np.save(ROOT / (s + "_labels.npy"), labels[s], allow_pickle=False)
        with gzip.open(ROOT / (s + "_residual_metadata.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["video_id", "residual_title", "case_preserved_residual_title", "removed_initial_tag", "stratum", "label"])
            writer.writerows(zip(ids[s], texts[s], form_texts[s], removed[s], groups[s], labels[s].tolist()))
    joblib.dump({"scaler": scaler, "tfidf": vectorizer}, ROOT / "preprocessing.joblib")
    checkpoint()
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, l1_ratio=0.0)
    ledger = ROOT / "fit_ledger.jsonl"

    def log(event):
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    log({"event": "fit_start", "model": "BT_residual", "params": model.get_params(), "utc": datetime.now(timezone.utc).isoformat()})
    tick = time.monotonic()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with threadpool_limits(limits=2):
                model.fit(matrices["train"], labels["train"])
    except BaseException as exc:
        log({"event": "fit_failed", "error": repr(exc), "seconds": time.monotonic() - tick})
        raise
    fit_seconds = time.monotonic() - tick
    log({"event": "fit_end", "seconds": fit_seconds, "n_iter": model.n_iter_.tolist()})
    require(fit_seconds <= 600 and int(model.n_iter_.max()) < 1000, "fit/convergence soft gate failed; do not retry")
    checkpoint()
    joblib.dump(model, ROOT / "BT_residual.joblib")
    np.savez(ROOT / "BT_residual_parameters.npz", coef=model.coef_, intercept=model.intercept_)
    scores = {s: np.column_stack([old_scores[s], model.decision_function(matrices[s])]) for s in SOURCES}
    for s in SOURCES:
        require(np.isfinite(scores[s]).all(), "nonfinite scores")
        with gzip.open(ROOT / (s + "_predictions.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["video_id", "label"] + [n + "_score" for n in NAMES])
            writer.writerows(zip(ids[s], labels[s].tolist(), *scores[s].T))

    def comparison(mask, split="validation"):
        y = labels[split][mask]
        mm = {name: metrics(y, scores[split][mask, j]) for j, name in enumerate(NAMES)}
        return {"n": len(y), "positives": int(y.sum()), "positive_rate": float(y.mean()) if len(y) else None,
            "models": mm, "delta_AP_residual_minus_B_tag": mm["BT_residual"]["AP"] - mm["B_tag"]["AP"] if np.unique(y).size == 2 else None,
            "delta_AP_residual_minus_BT_tag": mm["BT_residual"]["AP"] - mm["BT_tag"]["AP"] if np.unique(y).size == 2 else None}

    reports = {"train": comparison(np.ones(len(labels["train"]), dtype=bool), "train"),
        "validation": comparison(np.ones(930, dtype=bool)), "validation_nonoverlap": comparison(~overlap)}
    strata = {g: comparison(np.array(groups["validation"]) == g) for g in ("FREQUENT", "OTHER", "NO_TAG")}
    with np.load(OLD / "bootstrap.npz", allow_pickle=False) as old:
        draws = old["draws"].copy()
    require(draws.shape == (1000, 930) and draws.dtype == np.int32 and draws.min() >= 0 and draws.max() < 930, "saved draws invalid")
    arrays = {"draws": draws, "nonoverlap_mask": ~overlap}
    bootstrap = {}
    y = labels["validation"]
    for subset in ("full", "nonoverlap"):
        ap = np.full((1000, 3), np.nan)
        valid = np.zeros(1000, dtype=bool)
        for i, draw in enumerate(draws):
            checkpoint()
            selected = draw if subset == "full" else draw[~overlap[draw]]
            if np.unique(y[selected]).size != 2:
                continue
            valid[i] = True
            for j in range(3):
                ap[i, j] = average_precision_score(y[selected], scores["validation"][selected, j])
        delta = ap[:, 2, None] - ap[:, :2]
        require(valid.any(), "no valid bootstrap replicates")
        arrays.update({subset + "_ap": ap, subset + "_delta_ap": delta, subset + "_valid": valid})
        bootstrap[subset] = {"valid": int(valid.sum()), "invalid": int((~valid).sum()),
            "delta_order": ["residual_minus_B_tag", "residual_minus_BT_tag"],
            "ci95_linear": np.quantile(delta[valid], [.025, .975], axis=0, method="linear").T.tolist()}
    np.savez(ROOT / "bootstrap_replay.npz", **arrays)
    json_new(ROOT / "fingerprints_after.json", fingerprints())
    events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    require([e["event"] for e in events] == ["fit_start", "fit_end"], "unexpected fit ledger")
    external_reads = {Path(p) for p in READS if not Path(p).is_relative_to(ROOT)}
    require(external_reads == ALLOWED, "dataset read ledger mismatch")
    json_new(ROOT / "read_ledger.json", {"external_dataset_reads": sorted(str(p.relative_to(A2)) for p in external_reads), "other_datasets_opened": 0})
    result = {"status": "completed", "primary": "validation930 AP BT_residual minus saved B_tag",
        "comparisons": reports, "validation_tag_strata": strata, "bootstrap": bootstrap,
        "bootstrap_draws_source_sha256": declared[OLD / "bootstrap.npz"], "bootstrap_draws_reused_without_redraw": True,
        "practical_reference": .01, "practical_reference_is_significance_threshold": False,
        "fit_counts": {"classifiers": 1, "scalers": 1, "tfidf": 1}, "fit_seconds": fit_seconds,
        "total_seconds": time.monotonic() - started, "dimension": matrices["train"].shape[1], "other_datasets_opened": 0,
        "limitations": ["previously exposed validation: exploratory", "residual text can retain identity cues",
            "new fit and vocabulary changes prevent causal contribution attribution", "video bootstrap omits shared-series dependence",
            "budgets checked between operations; fit not interrupted"], "finished_utc": datetime.now(timezone.utc).isoformat()}
    checkpoint()
    json_new(ROOT / "results.json", result)
    print(json.dumps({"status": "completed", "classifier_fits": 1, "validation": reports["validation"], "nonoverlap_n": 908}))


if __name__ == "__main__":
    main()
