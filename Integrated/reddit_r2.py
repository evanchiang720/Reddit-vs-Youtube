"""Fit the fixed title-form probe once; keep R0/R1 frozen and test unopened."""

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import unicodedata
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from reddit_round1 import LR_PARAMS, load_partition, metrics, require, write_json


HERE = Path(__file__).resolve().parent
FEATURES = ("log_length", "digit_fraction", "punctuation_fraction", "has_question",
            "has_exclamation", "has_ellipsis", "has_bracket")
FROZEN = ("R0_model.joblib", "R1_model.joblib", "preprocessing.joblib",
          "validation_predictions.csv.gz", "results.json", "events.jsonl", "plan.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guard(event, arguments):
    if event == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
        name = os.fsdecode(arguments[0]).replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if name in ("test_inputs.csv.gz", "redditsubmissions.csv.gz"):
            raise PermissionError("test and raw archive access are not authorized")


def run():
    sys.addaudithook(guard)
    require(unicodedata.unidata_version == "15.0.0" and sklearn.__version__ == "1.9.1",
            "use the frozen course environment")
    output = HERE / "r2"
    require(not output.exists(), "R2 output already exists; no repeat fit is authorized")
    started = time.monotonic()
    original = HERE / "round1"
    old_verification = json.loads((original / "verification.json").read_text(encoding="utf-8"))
    frozen = {name: sha(original / name) for name in FROZEN}
    for name, digest in frozen.items():
        require(digest == old_verification["artifacts"][name]["sha256"], f"R0/R1 artifact changed: {name}")
    source_paths = {"r2_runner": Path(__file__).resolve(), "round1_helpers": HERE / "reddit_round1.py",
                    "manifest": HERE / "prepared/manifest.json",
                    "train": HERE / "prepared/train.csv.gz", "validation": HERE / "prepared/validation.csv.gz"}
    source_hashes = {name: sha(path) for name, path in source_paths.items()}
    manifest = json.loads(source_paths["manifest"].read_text(encoding="utf-8"))
    train, y_train = load_partition(HERE / "prepared", "train", manifest)
    validation, y_validation = load_partition(HERE / "prepared", "validation", manifest)
    for key in ("post_id", "group_id"):
        require(not {r[key] for r in train} & {r[key] for r in validation}, f"overlap: {key}")
    matrices = {name: np.asarray([[float(row[feature]) for feature in FEATURES] for row in rows], dtype=np.float64)
                for name, rows in (("train", train), ("validation", validation))}
    require(all(np.isfinite(matrix).all() and matrix.shape[1] == 7 for matrix in matrices.values()),
            "invalid seven-form-feature matrix")
    output.mkdir()
    write_json(output / "freeze_R0_R1.json", dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
               artifact_sha256=frozen, input_sha256=source_hashes,
               decision="R0/R1 data, parameters and fitted objects frozen; no retraining or changes based on R2 or test"))
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                hypothesis="Seven predeclared title-form features contain source-domain relative-popularity ranking signal",
                evidence="portable feature definition already fixed; R1 lexical validation does not answer R2 signal question",
                features=list(FEATURES), lr_params=LR_PARAMS,
                scaler="StandardScaler(with_mean=True,with_std=True), fitted on train only; retained for any later transfer",
                classifier_fit_limit=1, primary_metric="validation AP versus constant-ranking reference on the same validation posts",
                constant_validation_ap=float(y_validation.mean()),
                gate="AP <= constant: cancel transfer after at most one implementation check; AP > constant: candidate only, stop for discussion",
                stop="one fixed classifier fit; no tuning, new feature/model, automatic retry, YouTube access or test evaluation",
                work_budget_person_hours=1, run_timeout_seconds=600,
                input_sha256=source_hashes, frozen_R0_R1_sha256=frozen,
                environment=dict(python=sys.version.split()[0], sklearn=sklearn.__version__, numpy=np.__version__,
                                 unicode_database=unicodedata.unidata_version, executable=sys.executable))
    write_json(output / "plan.json", plan)

    def event(stage, **details):
        value = dict(stage=stage, wall_seconds=time.monotonic()-started, **details)
        with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value) + "\n")
        print(json.dumps(value), flush=True)

    event("freeze_and_plan_saved")
    scaler = StandardScaler(with_mean=True, with_std=True)
    x_train = scaler.fit_transform(matrices["train"])
    x_validation = scaler.transform(matrices["validation"])
    model = LogisticRegression(**LR_PARAMS)
    event("classifier_fit_started")
    fit_started = time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x_train, y_train)
    fit_seconds = time.monotonic()-fit_started
    with (output / "R2_pipeline.joblib").open("xb") as stream:
        joblib.dump(dict(scaler=scaler, model=model, feature_names=list(FEATURES)), stream, compress=3)
    event("classifier_fit_completed", classifier_fits=1, fit_seconds=fit_seconds,
          iterations=model.n_iter_.tolist(), warnings=[str(w.message) for w in caught])
    scores = {"train": model.decision_function(x_train), "validation": model.decision_function(x_validation)}
    reports = {name: metrics(rows, truth, scores[name]) for name, rows, truth in
               (("train", train, y_train), ("validation", validation, y_validation))}
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("post_id", "group_id", "community", "label", "R2_score"))
    writer.writerows((r["post_id"], r["group_id"], r["subreddit"], int(y), float(score))
                     for r, y, score in zip(validation, y_validation, scores["validation"]))
    with (output / "validation_predictions.csv.gz").open("xb") as stream:
        stream.write(gzip.compress(buffer.getvalue().encode("utf-8"), mtime=0))
    warning_records = [dict(category=w.category.__name__, message=str(w.message)) for w in caught]
    ap = reports["validation"]["pooled_ap"]
    reference = float(y_validation.mean())
    results = dict(classifier_fits=1, scaler_fits=1, metrics=reports, constant_reference_ap=reference,
                   delta_ap_vs_constant=ap-reference, source_gate_passed=ap > reference,
                   decision="cancel YouTube transfer after an implementation check" if ap <= reference else
                            "retain candidate only; no automatic YouTube experiment; discuss evidence and target feasibility",
                   fit_seconds=fit_seconds, iterations=model.n_iter_.tolist(), warnings=warning_records,
                   lr_params=LR_PARAMS, features=list(FEATURES),
                   coefficients=[dict(feature=feature, standardized_coefficient=float(coef),
                                      train_mean=float(mean), train_scale=float(scale))
                                 for feature, coef, mean, scale in zip(FEATURES, model.coef_[0], scaler.mean_, scaler.scale_)],
                   intercept=float(model.intercept_[0]), environment=plan["environment"],
                   input_sha256=source_hashes, frozen_R0_R1_sha256=frozen,
                   test_files_opened=False, raw_archive_opened=False, youtube_accessed=False,
                   limitations=["validation descriptive evidence only; no uncertainty interval", "no causal or cross-platform inference",
                                "R2 is a separate form-only probe, not the R1 lexical main model"],
                   wall_seconds=time.monotonic()-started)
    require(all(sha(original / name) == digest for name, digest in frozen.items()), "frozen R0/R1 changed")
    require(all(sha(path) == source_hashes[name] for name, path in source_paths.items()), "R2 input/source changed")
    write_json(output / "results.json", results)
    event("results_saved_stop", classifier_fits=1, validation_ap=ap, reference_ap=reference,
          delta_ap_vs_constant=ap-reference, source_gate_passed=ap > reference)


if __name__ == "__main__":
    run()
