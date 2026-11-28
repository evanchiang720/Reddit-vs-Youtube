"""Two fixed YouTube RF fits; only frozen training and validation inputs."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"

import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
A2 = ROOT.parent
ENVIRONMENT_ROOT = (A2 / ".venv-semantic").resolve()
DEPENDENCY_DATA_SUFFIXES = {".csv", ".gz", ".npy", ".npz", ".joblib", ".pkl", ".parquet",
                            ".zip", ".bz2", ".xz", ".jpg", ".jpeg", ".png", ".webp"}
TAG = A2 / "youtube_tag_control_20261127"
OLD = A2 / "transfer_r2_20261127/inputs/Youtube"
FORM = ("log_length", "digit_fraction", "punctuation_fraction", "has_question",
        "has_exclamation", "has_ellipsis", "has_bracket")
RF_PARAMS = dict(n_estimators=100, max_depth=12, min_samples_leaf=20, max_features=1.0,
    bootstrap=True, class_weight=None, n_jobs=2, random_state=20261124)
INPUTS = {TAG / name for name in ("preprocessing.joblib", "bootstrap.npz", "results.json", "plan.json",
    "run_experiment.py", "verification.json")}
INPUTS |= {TAG / (split + suffix) for split in ("train", "validation") for suffix in
           ("_B_tag.npz", "_BT_tag.npz", "_labels.npy", "_metadata.csv.gz")}
INPUTS |= {OLD / "prepared" / (split + ".csv.gz") for split in ("train", "validation")}
INPUTS |= {OLD / "final_test/results.json", OLD / "youtube_final_test.py",
           A2 / "reddit_nonlinear_20261127/plan.json"}
READS, PROTECTED = set(), set()


def require(condition, message):
    if not condition:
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
            require(path.is_relative_to(ROOT), "write outside current experiment: " + str(path))
        elif path.is_relative_to(ENVIRONMENT_ROOT):
            # lazy package code/resources may be read, never package datasets or environment writes
            require(path.suffix.lower() not in DEPENDENCY_DATA_SUFFIXES,
                    "blocked dependency dataset read: " + str(path))
        elif path.is_relative_to(A2):
            require(path in INPUTS or path in PROTECTED or path.is_relative_to(ROOT),
                    "unapproved course read: " + str(path))
            if not path.is_relative_to(ROOT):
                READS.add(str(path.relative_to(A2)))


sys.addaudithook(guard)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalize(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def max_error(left, right):
    difference = (left - right).tocsr()
    return float(np.max(np.abs(difference.data))) if difference.nnz else 0.0


def metrics(y, score):
    require(np.isfinite(score).all(), "nonfinite predictions")
    return dict(AP=float(average_precision_score(y, score)), AUC=float(roc_auc_score(y, score)))


def main():
    started = time.monotonic()
    plan_path = ROOT / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    require(plan["status"] == "frozen" and plan["classifier_fit_limit"] == 2, "scope mismatch")
    require(plan["rf_params"] == RF_PARAMS and type(plan["rf_params"]["max_features"]) is float,
            "RF configuration/type changed")
    require(plan["budgets"] == {"process_seconds_hard": 900, "disk_bytes": 64 * 1024**2}, "budget changed")
    require(plan["bootstrap"] == {"replicates": 1000, "seed": 20261124, "unit": "video"}, "draw protocol changed")
    environment = dict(python=sys.version.split()[0], unicode=unicodedata.unidata_version,
        sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)
    require(environment == plan["environment"], "environment changed")
    declared = {A2 / key: value for key, value in plan["input_sha256"].items()}
    require(set(declared) == INPUTS, "source allowlist changed")
    PROTECTED.update(A2 / key for key in plan["protected_sha256"])
    frozen = {**declared, **{A2 / key: value for key, value in plan["protected_sha256"].items()},
              Path(__file__).resolve(): plan["script_sha256"],
              ROOT / "supervise.py": plan["supervisor_sha256"], plan_path: sha(plan_path)}

    def fingerprints():
        actual = {str(path.relative_to(A2)): sha(path) for path in frozen}
        require(all(actual[str(path.relative_to(A2))] == value for path, value in frozen.items()), "frozen input changed")
        return actual

    def checkpoint():
        require(time.monotonic() - started < 900, "time budget exhausted; no retry")
        disk = sum(path.stat().st_size for path in ROOT.rglob("*") if path.is_file())
        require(disk <= 64 * 1024**2, "matrix/output disk budget exceeded; no fallback")
        return disk

    before = fingerprints()
    json_new(ROOT / "run_started.json", {"utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()})
    json_new(ROOT / "fingerprints_before.json", before)
    prep = joblib.load(TAG / "preprocessing.joblib")
    require(len(prep["year_encoder"].categories_) == 1 and len(prep["year_encoder"].categories_[0]) == 9,
            "year encoding is not the expected nine columns")
    require(len(prep["tag_encoder"].categories_) == 1 and len(prep["tag_encoder"].categories_[0]) == 28,
            "tag encoding is not the expected 28 columns")
    require(prep["duration_scaler"].n_features_in_ == 1 and prep["form_scaler"].n_features_in_ == 7,
            "scaler layout changed")
    require(len(prep["tfidf"].vocabulary_) == 3808, "title vocabulary changed")
    matrices, labels, ids, alignment = {}, {}, {}, {}
    for split, count, positive in (("train", 4482, 1121), ("validation", 930, 210)):
        source = rows(OLD / "prepared" / (split + ".csv.gz"))
        source = [row for row in source if row["has_thumbnail"].strip().lower() in ("true", "1", "1.0")
                  and row["publish_date"] < "2026-10-30"]
        metadata = rows(TAG / (split + "_metadata.csv.gz"))
        ids[split] = [row["video_id"] for row in source]
        y = np.asarray([float(row["views"]) > 4094 for row in source], dtype=np.int8)
        labels[split] = np.load(TAG / (split + "_labels.npy"), allow_pickle=False)
        require(len(source) == count and len(set(ids[split])) == count and int(y.sum()) == positive,
                "cohort count/positive mismatch")
        require(np.array_equal(y, labels[split]), "frozen label mismatch")
        require(ids[split] == [row["video_id"] for row in metadata], "frozen video order mismatch")
        require([normalize(row["title"]) for row in source] == [row["normalized_title"] for row in metadata],
                "frozen title order mismatch")
        require(np.array_equal(y, np.asarray([int(row["label"]) for row in metadata])), "metadata labels differ")
        if split == "train":
            require(float(np.quantile([float(row["views"]) for row in source], .75)) == 4094.0,
                    "training q75 changed")
        b_tag = sparse.load_npz(TAG / (split + "_B_tag.npz")).tocsr()
        bt_tag = sparse.load_npz(TAG / (split + "_BT_tag.npz")).tocsr()
        require(b_tag.shape == (count, 40) and bt_tag.shape == (count, 3855), "saved matrix shape mismatch")
        years = np.array([int(row["year"]) for row in source]).reshape(-1, 1)
        weekdays = np.array([int(row["weekday"]) for row in source])
        angle = 2 * np.pi * weekdays / 7
        duration = np.log1p(np.array([float(row["duration_seconds"]) for row in source])).reshape(-1, 1)
        b = sparse.hstack((prep["year_encoder"].transform(years),
            sparse.csr_matrix(np.column_stack((np.sin(angle), np.cos(angle)))),
            sparse.csr_matrix(prep["duration_scaler"].transform(duration))), format="csr")
        tags = prep["tag_encoder"].transform(np.array([row["mapped_group"] for row in metadata]).reshape(-1, 1))
        forms = prep["form_scaler"].transform(np.array([[float(row[key]) for key in FORM] for row in source]))
        text = prep["tfidf"].transform([normalize(row["title"]) for row in source])
        b_replay = sparse.hstack((b, tags), format="csr")
        bt_replay = sparse.hstack((b, tags, sparse.csr_matrix(forms), text), format="csr")
        errors = {"B_tag": max_error(b_replay, b_tag), "BT_tag": max_error(bt_replay, bt_tag),
                  "shared_background": max_error(b_tag[:, :12], bt_tag[:, :12]),
                  "shared_tag": max_error(b_tag[:, 12:40], bt_tag[:, 12:40])}
        require(max(errors.values()) <= 1e-12, "frozen pure-transform/layout replay mismatch")
        sliced = {"B": b_tag[:, :12], "BT": sparse.hstack((bt_tag[:, :12], bt_tag[:, 40:]), format="csr")}
        require(sliced["B"].shape == (count, 12) and sliced["BT"].shape == (count, 3827), "sliced shape mismatch")
        matrices[split] = {name: x.astype(np.float32).tocsr() for name, x in sliced.items()}
        for name, x in matrices[split].items():
            require(np.isfinite(x.data).all(), "nonfinite feature values")
            sparse.save_npz(ROOT / (split + "_" + name + ".npz"), x)
        np.save(ROOT / (split + "_labels.npy"), labels[split], allow_pickle=False)
        with gzip.open(ROOT / (split + "_metadata.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("video_id", "normalized_title", "label"))
            writer.writerows((row["video_id"], row["normalized_title"], row["label"]) for row in metadata)
        alignment[split] = dict(count=count, positives=positive, transform_max_error=errors,
                                dimensions={name: x.shape[1] for name, x in matrices[split].items()})
        checkpoint()
    require(not set(ids["train"]) & set(ids["validation"]), "video overlap")
    old = json.loads((OLD / "final_test/results.json").read_text(encoding="utf-8"))
    require(old["counts"]["train"] == 4482 and old["counts"]["validation"] == 930
            and old["train_q75_views"] == 4094, "historical reference cohort mismatch")
    history = {}
    for name, source_name, dimension in (("LR_B", "B", 12), ("LR_BT", "BT_tfidf", 3827)):
        report = old["primary_models"][source_name]
        require(report["features"] == dimension, "historical feature dimension mismatch")
        history[name] = {split: {"AP": report[split]["ap"], "AUC": report[split]["roc_auc"]}
                         for split in ("train", "validation")}
    old = None
    saved_boot = np.load(TAG / "bootstrap.npz", allow_pickle=False)
    draws = saved_boot["draws"]
    require(draws.shape == (1000, 930) and draws.dtype == np.int32 and draws.min() >= 0 and draws.max() < 930,
            "frozen draw format mismatch")
    tag_result = json.loads((TAG / "results.json").read_text(encoding="utf-8"))
    require(tag_result["counts"] == {"train": 4482, "validation": 930}
            and tag_result["bootstrap"]["replicates"] == 1000 and tag_result["bootstrap"]["seed"] == 20261124,
            "draw provenance mismatch")
    require(json.loads((A2 / "reddit_nonlinear_20261127/plan.json").read_text(encoding="utf-8"))["rf_params"]
            == RF_PARAMS, "cross-domain RF configuration differs")
    json_new(ROOT / "alignment_audit.json", dict(environment=environment, cohorts=alignment,
        layout="9 year + 2 weekday + 1 duration; remove 28 independent tags; retain 7 forms + 3808 TFIDF",
        preprocessing_fits=0, historical_LR_environment="sklearn 1.2.1; original fitted preprocessing bytes unavailable",
        original_LR_reference=history, reused_draw_shape=list(draws.shape), test_data_opened=False))
    reports, scores, fit_seconds = {}, {}, {}
    for name in ("B", "BT"):
        model = RandomForestClassifier(**RF_PARAMS)
        with (ROOT / "fit_ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "fit_start", "model": "RF_" + name, "params": RF_PARAMS}) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        tick = time.monotonic()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with threadpool_limits(limits=2):
                model.fit(matrices["train"][name], labels["train"])
        fit_seconds[name] = time.monotonic() - tick
        with (ROOT / "fit_ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "fit_end", "model": "RF_" + name, "seconds": fit_seconds[name],
                                     "trees": len(model.estimators_)}) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        require(len(model.estimators_) == 100 and np.array_equal(model.classes_, [0, 1]), "fitted forest mismatch")
        joblib.dump(model, ROOT / ("RF_" + name + ".joblib"), compress=3)
        scores[name] = {split: model.predict_proba(matrices[split][name])[:, 1] for split in matrices}
        reports["RF_" + name] = {split: metrics(labels[split], scores[name][split]) for split in matrices}
        reports["RF_" + name]["train_validation_gap"] = {metric: reports["RF_" + name]["train"][metric]
            - reports["RF_" + name]["validation"][metric] for metric in ("AP", "AUC")}
        checkpoint()
    for split in matrices:
        with gzip.open(ROOT / (split + "_predictions.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("video_id", "label", "RF_B_score", "RF_BT_score"))
            writer.writerows(zip(ids[split], labels[split].tolist(), scores["B"][split], scores["BT"][split]))
    ap = np.full((1000, 2), np.nan)
    valid = np.zeros(1000, dtype=bool)
    for index, draw in enumerate(draws):
        y = labels["validation"][draw]
        if np.unique(y).size == 2:
            valid[index] = True
            for column, name in enumerate(("B", "BT")):
                ap[index, column] = average_precision_score(y, scores[name]["validation"][draw])
    require(valid.any() and np.array_equal(valid, saved_boot["valid"]), "draw validity/order mismatch")
    delta = ap[:, 1] - ap[:, 0]
    ci = np.quantile(delta[valid], [.025, .975], method="linear").tolist()
    np.savez(ROOT / "bootstrap_results.npz", draws=draws, ap=ap, delta_ap=delta, valid=valid)
    events = [json.loads(line) for line in (ROOT / "fit_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    require([event["event"] for event in events] == ["fit_start", "fit_end", "fit_start", "fit_end"], "unexpected fit count")
    json_new(ROOT / "fingerprints_after.json", fingerprints())
    json_new(ROOT / "read_ledger.json", dict(source_reads=sorted(READS), test_data_opened=False,
                                              note="Historical results JSON read only to extract train/validation reference metrics"))
    disk = checkpoint()
    result = dict(status="completed", environment=environment, classifier_fits=2, preprocessing_fits=0,
        counts={split: len(ids[split]) for split in ids}, dimensions={"B": 12, "BT": 3827}, models=reports,
        historical_LR_reference=history,
        historical_LR_validation_title_delta=history["LR_BT"]["validation"]["AP"]-history["LR_B"]["validation"]["AP"],
        primary="validation AP RF_BT minus RF_B",
        delta_AP=reports["RF_BT"]["validation"]["AP"]-reports["RF_B"]["validation"]["AP"],
        bootstrap=dict(replicates=1000, valid=int(valid.sum()), invalid=int((~valid).sum()),
                       ci95_linear=ci, unit="video", source="existing tag-control draws"),
        decision="positive increment supported" if ci[0] > 0 else ("negative increment supported" if ci[1] < 0 else "uncertain increment"),
        stop="completed two fixed fits; no tuning/new models regardless of result",
        fit_seconds=fit_seconds, total_seconds=time.monotonic()-started, disk_bytes_before_result=disk,
        limitations=plan["limitations"], finished_utc=datetime.now(timezone.utc).isoformat())
    json_new(ROOT / "results.json", result)
    checkpoint()
    print(json.dumps({key: result[key] for key in ("status", "classifier_fits", "delta_AP", "bootstrap", "fit_seconds", "total_seconds")}))


if __name__ == "__main__":
    main()
