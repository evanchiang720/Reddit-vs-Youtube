"""Run the two frozen Reddit classifiers once, using training and validation only."""

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time
import unicodedata
import warnings

import joblib
import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_info


HERE = Path(__file__).resolve().parent
LR_PARAMS = dict(C=1.0, l1_ratio=0.0, solver="lbfgs", fit_intercept=True,
                 class_weight=None, tol=1e-4, max_iter=1000, warm_start=False)
TEXT_PARAMS = dict(analyzer="word", lowercase=False, strip_accents=None,
                   token_pattern=r"(?u)\b\w\w+\b", ngram_range=(1, 1),
                   stop_words=None, min_df=5, max_df=1.0, max_features=10000,
                   norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
LIMIT_SECONDS = 1800


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def normalized_title(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def load_partition(prepared, name, manifest):
    # this allowlist prevents this runner from loading the test or original archive
    require(name in ("train", "validation"), "partition not authorized")
    path = prepared / f"{name}.csv.gz"
    raw = path.read_bytes()
    expected = manifest["files"][path.name]
    require(len(raw) == expected["bytes"] and digest(raw) == expected["sha256"],
            f"frozen bytes differ: {name}")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = manifest["partition_summary"][name]
    require(len(rows) == summary["retained_records"], f"row count differs: {name}")
    ids = [row["post_id"] for row in rows]
    require(ids == sorted(ids) and len(ids) == len(set(ids)), f"post order differs: {name}")
    thresholds = {entry["community"]: entry["q75_times_four"]
                  for entry in manifest["eligible_community_thresholds"]}
    for row in rows:
        require(int(row["label"]) == int(4 * int(row["score"]) > thresholds[row["subreddit"]]),
                f"label differs: {name}/{row['post_id']}")
        require(0 <= int(row["hour"]) < 24 and 0 <= int(row["weekday"]) < 7,
                "invalid UTC context")
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    require(int(labels.sum()) == summary["positive_records"], "positive count differs")
    return rows, labels


def categorical(rows):
    return np.asarray([[row["subreddit"], row["year"]] for row in rows], dtype=object)


def cyclic(rows):
    hour = np.asarray([int(row["hour"]) for row in rows], dtype=np.float64)
    weekday = np.asarray([int(row["weekday"]) for row in rows], dtype=np.float64)
    return sparse.csr_matrix(np.column_stack((np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                                              np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7))))


def metrics(rows, labels, scores):
    require(np.isfinite(scores).all(), "nonfinite predictions")
    communities = np.asarray([row["subreddit"] for row in rows])
    per_community = []
    for name in sorted(set(communities)):
        mask = communities == name
        truth, prediction = labels[mask], scores[mask]
        two_class = len(np.unique(truth)) == 2
        per_community.append(dict(community=str(name), posts=int(mask.sum()),
                                  positives=int(truth.sum()), positive_fraction=float(truth.mean()),
                                  two_class=two_class,
                                  ap=float(average_precision_score(truth, prediction)) if two_class else None,
                                  roc_auc=float(roc_auc_score(truth, prediction)) if two_class else None))
    valid = [row for row in per_community if row["two_class"]]
    return dict(posts=len(rows), positives=int(labels.sum()), positive_fraction=float(labels.mean()),
                pooled_ap=float(average_precision_score(labels, scores)),
                pooled_roc_auc=float(roc_auc_score(labels, scores)),
                macro_ap=float(np.mean([row["ap"] for row in valid])) if valid else None,
                macro_ap_communities=len(valid), total_communities=len(per_community),
                macro_ap_posts=sum(row["posts"] for row in valid), per_community=per_community)


def run(output):
    require(unicodedata.unidata_version == "15.0.0", "use the course Python Unicode 15.0.0")
    require(sklearn.__version__ == "1.9.1", "review the frozen API before changing sklearn")
    require(not output.exists(), "round output exists; do not repeat either classifier fit")
    def block_forbidden_input(event_name, arguments):
        if event_name == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
            filename = os.fsdecode(arguments[0]).replace("\\", "/").rsplit("/", 1)[-1].casefold()
            if filename in ("test_inputs.csv.gz", "redditsubmissions.csv.gz"):
                raise PermissionError("test and raw archive access are outside this experiment")
    sys.addaudithook(block_forbidden_input)
    started = time.monotonic()
    prepared = HERE / "prepared"
    manifest_bytes = (prepared / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    train, y_train = load_partition(prepared, "train", manifest)
    validation, y_validation = load_partition(prepared, "validation", manifest)
    for field in ("post_id", "group_id"):
        require(not {row[field] for row in train} & {row[field] for row in validation},
                f"cross-partition overlap: {field}")
    require(not {normalized_title(row["title"]) for row in train} &
            {normalized_title(row["title"]) for row in validation}, "normalized titles overlap")
    environment = dict(python=platform.python_version(), executable=sys.executable,
                       unicode_database=unicodedata.unidata_version, numpy=np.__version__,
                       scipy=scipy.__version__, sklearn=sklearn.__version__, joblib=joblib.__version__,
                       thread_environment={key: os.environ.get(key) for key in
                                           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                       threadpools=threadpool_info())
    input_hashes = {name: manifest["files"][f"{name}.csv.gz"]["sha256"]
                    for name in ("train", "validation")}
    input_hashes["manifest.json"] = digest(manifest_bytes)
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                hypothesis="H-L: fixed title word TF-IDF adds held-out popularity ranking information beyond community and UTC context",
                evidence="pre-experiment v2 protocol; 16 qualified communities, community/year concentration; length alone shows no clear separation",
                minimal_experiment="R0 context logistic regression versus R1 identical context plus word TF-IDF; one classifier fit each",
                primary_metric="validation pooled AP; descriptive R1 minus R0; no test metrics or bootstrap in this round",
                auxiliary_metrics=["train/validation ROC-AUC", "train/validation AP", "per-community AP", "macro-AP with coverage"],
                success="positive validation delta is preliminary support only, not a significance or test-generalization claim",
                failure="nonpositive delta or heterogeneous gains are retained; no automatic tuning, extra models, changed labels or split",
                decision="analyze the two fixed fits and cases; stop for user discussion before any further experiment or test access",
                classifier_fit_limit=2, wall_checkpoint_seconds=LIMIT_SECONDS,
                stop_rules=["stop on hash/count/label/isolation mismatch before fitting", "record convergence warning and stop after analysis, no retry",
                            "stage wall checkpoint above 1800 seconds aborts subsequent stages", "exceptions do not trigger reruns"],
                lr_params=LR_PARAMS, tfidf_params={**TEXT_PARAMS, "dtype": "float64"},
                context_encoding="train-only community/year one-hot ignore unknown + sin/cos UTC hour/weekday; block weights 1; no scaler",
                data_sha256=input_hashes, environment=environment,
                authorized_input_files=["prepared/manifest.json", "prepared/train.csv.gz", "prepared/validation.csv.gz"],
                test_files_opened=False, raw_archive_opened=False)
    output.mkdir()
    write_json(output / "plan.json", plan)
    log_path = output / "events.jsonl"
    completed_fits = 0

    def event(stage, **details):
        elapsed = time.monotonic() - started
        entry = dict(stage=stage, wall_seconds=elapsed, successful_classifier_fits=completed_fits, **details)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        if elapsed > LIMIT_SECONDS:
            raise TimeoutError("30 minute wall checkpoint exceeded; no further fitting")

    event("inputs_validated_plan_saved")
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
    context_train = sparse.hstack((encoder.fit_transform(categorical(train)), cyclic(train)), format="csr")
    context_validation = sparse.hstack((encoder.transform(categorical(validation)), cyclic(validation)), format="csr")
    context_names = list(encoder.get_feature_names_out(["community", "year"])) + ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
    vectorizer = TfidfVectorizer(**TEXT_PARAMS, dtype=np.float64)
    text_train = vectorizer.fit_transform([normalized_title(row["title"]) for row in train])
    text_validation = vectorizer.transform([normalized_title(row["title"]) for row in validation])
    vocabulary_names = vectorizer.get_feature_names_out().tolist()
    require(text_train.shape[1] <= 10000 and text_train.shape[1] > 0, "unexpected vocabulary size")
    event("features_ready", context_features=context_train.shape[1], vocabulary_size=len(vocabulary_names))
    matrices = {"R0": (context_train, context_validation),
                "R1": (sparse.hstack((context_train, text_train), format="csr"),
                       sparse.hstack((context_validation, text_validation), format="csr"))}
    models, predictions, reports = {}, {}, {}
    for name in ("R0", "R1"):
        event("classifier_fit_started", model=name)
        model = LogisticRegression(**LR_PARAMS)
        fit_started = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(matrices[name][0], y_train)
        completed_fits += 1
        fit_seconds = time.monotonic() - fit_started
        models[name] = model
        # save each successful fit immediately, without requiring later analysis to succeed
        with (output / f"{name}_model.joblib").open("xb") as stream:
            joblib.dump(model, stream, compress=3)
        event("classifier_fit_completed", model=name, fit_seconds=fit_seconds,
              iterations=model.n_iter_.tolist(), warnings=[str(item.message) for item in caught])
        predictions[name] = {}
        reports[name] = dict(fit_seconds=fit_seconds, iterations=model.n_iter_.tolist(),
                             warnings=[dict(category=item.category.__name__, message=str(item.message)) for item in caught],
                             features=matrices[name][0].shape[1])
        for partition, rows, truth, matrix in (("train", train, y_train, matrices[name][0]),
                                                ("validation", validation, y_validation, matrices[name][1])):
            scores = model.decision_function(matrix)
            predictions[name][partition] = scores
            reports[name][partition] = metrics(rows, truth, scores)
    event("two_classifier_fits_complete")
    with (output / "preprocessing.joblib").open("xb") as stream:
        joblib.dump(dict(encoder=encoder, vectorizer=vectorizer, context_feature_names=context_names,
                        title_feature_names=vocabulary_names, normalization="NFKC/casefold/collapse whitespace; Unicode15"), stream, compress=3)
    fields = ["post_id", "group_id", "community", "label", "R0_score", "R1_score"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for index, row in enumerate(validation):
        writer.writerow(dict(post_id=row["post_id"], group_id=row["group_id"], community=row["subreddit"],
                             label=int(y_validation[index]), R0_score=float(predictions["R0"]["validation"][index]),
                             R1_score=float(predictions["R1"]["validation"][index])))
    with (output / "validation_predictions.csv.gz").open("xb") as stream:
        stream.write(gzip.compress(buffer.getvalue().encode("utf-8"), mtime=0))
    document_frequency = np.asarray(text_train.getnnz(axis=0)).ravel()
    coefficients = dict(interpretation="conditional associations under this fixed representation/regularization, not causal effects")
    for name in ("R0", "R1"):
        weights = models[name].coef_[0]
        entry = dict(intercept=float(models[name].intercept_[0]),
                     context=[dict(feature=str(feature), coefficient=float(value))
                              for feature, value in zip(context_names, weights[:len(context_names)])])
        if name == "R1":
            text_weights = weights[len(context_names):]
            order = np.argsort(text_weights, kind="stable")
            def word_record(index):
                return dict(token=vocabulary_names[index], coefficient=float(text_weights[index]),
                            training_document_frequency=int(document_frequency[index]))
            entry["text_top_negative"] = [word_record(int(i)) for i in order[:15]]
            entry["text_top_positive"] = [word_record(int(i)) for i in order[-15:][::-1]]
        coefficients[name] = entry
    write_json(output / "coefficients.json", coefficients)
    cases = {name: [] for name in ("true_positive", "false_negative", "true_negative", "false_positive")}
    ordered = sorted(range(len(validation)), key=lambda index: int(digest(("cases-v2|" + validation[index]["post_id"]).encode("ascii")), 16))
    for index in ordered:
        truth = int(y_validation[index])
        predicted = int(predictions["R1"]["validation"][index] >= 0)
        category = ("true_positive" if predicted else "false_negative") if truth else ("false_positive" if predicted else "true_negative")
        if len(cases[category]) < 2:
            row = validation[index]
            cases[category].append(dict(post_id=row["post_id"], group_id=row["group_id"], community=row["subreddit"],
                                        title=row["title"], label=truth, R1_predicted_class=predicted,
                                        R0_score=float(predictions["R0"]["validation"][index]),
                                        R1_score=float(predictions["R1"]["validation"][index])))
    write_json(output / "cases.json", dict(selection="R1 decision_score>=0; first two per truth/correctness cell by SHA256(cases-v2|post_id)", cases=cases))
    results = dict(status="two fixed classifier fits completed; stop for analysis; no automatic tuning",
                   classifier_fits=completed_fits, lr_params=LR_PARAMS,
                   tfidf_params={**TEXT_PARAMS, "dtype": "float64"}, data_sha256=input_hashes,
                   environment=environment, context_features=len(context_names), vocabulary_size=len(vocabulary_names),
                   models=reports,
                   validation_delta_ap=reports["R1"]["validation"]["pooled_ap"] - reports["R0"]["validation"]["pooled_ap"],
                   constant_reference={name: dict(ap=float(truth.mean()), roc_auc=0.5)
                                       for name, truth in (("train", y_train), ("validation", y_validation))},
                   validation_inference="descriptive only; no confidence interval or test evidence computed",
                   case_threshold=0.0, test_files_opened=False, raw_archive_opened=False,
                   wall_seconds=time.monotonic()-started)
    write_json(output / "results.json", results)
    event("results_saved_stop", validation_delta_ap=results["validation_delta_ap"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "round1")
    arguments = parser.parse_args()
    run(arguments.output.resolve())
