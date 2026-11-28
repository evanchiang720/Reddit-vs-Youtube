"""One target-supervised RF fit adding a frozen source score to fixed background."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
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
ENV = (A2 / ".venv-semantic").resolve()
DATA_SUFFIXES = {".csv", ".gz", ".npy", ".npz", ".joblib", ".pkl", ".parquet", ".zip", ".bz2", ".xz", ".jpg", ".jpeg", ".png", ".webp"}
RF = A2 / "youtube_nonlinear_20261127"
TRANSFER = A2 / "transfer_r2_validation_20261127"
OLD = A2 / "transfer_r2_20261127/inputs/Youtube/prepared"
FORM = ("log_length", "digit_fraction", "punctuation_fraction", "has_question", "has_exclamation", "has_ellipsis", "has_bracket")
RF_PARAMS = dict(n_estimators=100, max_depth=12, min_samples_leaf=20, max_features=1.0,
    bootstrap=True, class_weight=None, n_jobs=2, random_state=20261124)
INPUTS = {RF / name for name in ("RF_B.joblib", "results.json", "plan.json", "verification_resolution.json")}
INPUTS |= {RF / (split + suffix) for split in ("train", "validation") for suffix in
           ("_B.npz", "_labels.npy", "_metadata.csv.gz", "_predictions.csv.gz")}
INPUTS |= {OLD / (split + ".csv.gz") for split in ("train", "validation")}
INPUTS |= {A2 / name for name in ("r2/results.json", "r2/R2_pipeline.joblib",
    "transfer_r2_validation_20261127/target_arrays.npz", "transfer_r2_validation_20261127/validation_predictions.csv.gz",
    "transfer_r2_validation_20261127/results.json", "youtube_tag_control_20261127/bootstrap.npz")}
READS, PROTECTED = set(), set()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def guard(event, args):
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise PermissionError("network and child subprocess disabled")
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR)))
        if writing:
            require(path.is_relative_to(ROOT), "write outside current experiment")
        elif path.is_relative_to(ENV):
            require(path.suffix.lower() not in DATA_SUFFIXES, "dependency dataset read blocked")
        elif path.is_relative_to(A2):
            require(path in INPUTS or path in PROTECTED or path.is_relative_to(ROOT), "unapproved course read: " + str(path))
            if not path.is_relative_to(ROOT):
                READS.add(path.relative_to(A2).as_posix())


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


def normalized(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def title_form(title):
    compact = "".join(c for c in unicodedata.normalize("NFKC", title) if not c.isspace())
    kinds = [unicodedata.category(c) for c in compact]
    denominator = max(len(compact), 1)
    return (math.log1p(len(compact)), kinds.count("Nd") / denominator,
        sum(c.startswith("P") for c in kinds) / denominator, int("?" in compact), int("!" in compact),
        int("..." in compact), int(any(c in ("Ps", "Pe") for c in kinds)))


def metrics(y, score):
    require(np.isfinite(score).all(), "nonfinite scores")
    return dict(AP=float(average_precision_score(y, score)), AUC=float(roc_auc_score(y, score)))


def main():
    tick = time.monotonic()
    plan_path = ROOT / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    require(plan["status"] == "frozen" and plan["classifier_fit_limit"] == 1, "scope differs")
    require(plan["rf_params"] == RF_PARAMS and type(plan["rf_params"]["max_features"]) is float, "RF params/type differ")
    require(plan["budgets"] == {"process_seconds_hard": 300, "disk_bytes": 32 * 1024**2}, "budget differs")
    environment = dict(python=sys.version.split()[0], unicode=unicodedata.unidata_version,
        sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)
    require(environment == plan["environment"], "environment differs")
    declared = {A2 / key: value for key, value in plan["input_sha256"].items()}
    require(set(declared) == INPUTS, "source allowlist differs")
    PROTECTED.update(A2 / key for key in plan["protected_sha256"])
    frozen = {**declared, **{A2 / key: value for key, value in plan["protected_sha256"].items()},
        ROOT / "run_experiment.py": plan["script_sha256"], ROOT / "supervise.py": plan["supervisor_sha256"], plan_path: sha(plan_path)}

    def fingerprints():
        actual = {p.relative_to(A2).as_posix(): sha(p) for p in frozen}
        require(all(actual[p.relative_to(A2).as_posix()] == value for p, value in frozen.items()), "frozen input changed")
        return actual

    def checkpoint():
        require(time.monotonic()-tick < 300, "time budget exhausted")
        disk = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        require(disk <= 32 * 1024**2, "disk budget exceeded")
        return disk

    before = fingerprints()
    json_new(ROOT / "run_started.json", dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid()))
    json_new(ROOT / "fingerprints_before.json", before)
    old_plan = json.loads((RF / "plan.json").read_text(encoding="utf-8"))
    require(old_plan["rf_params"] == RF_PARAMS, "baseline forest configuration differs")
    resolution = json.loads((RF / "verification_resolution.json").read_text(encoding="utf-8"))
    require(resolution["unresolved_fail_count"] == 0 and resolution["all_input_and_protected_hashes_unchanged"], "baseline verification unresolved")
    baseline = joblib.load(RF / "RF_B.joblib")
    require(all(baseline.get_params()[key] == value for key, value in RF_PARAMS.items())
            and baseline.n_features_in_ == 12 and np.array_equal(baseline.classes_, [0, 1]), "baseline model differs")
    old_results = json.loads((RF / "results.json").read_text(encoding="utf-8"))
    source = json.loads((A2 / "r2/results.json").read_text(encoding="utf-8"))
    require(source["features"] == list(FORM) and [v["feature"] for v in source["coefficients"]] == list(FORM), "source feature order differs")
    coef = np.asarray([v["standardized_coefficient"] for v in source["coefficients"]])
    mean = np.asarray([v["train_mean"] for v in source["coefficients"]])
    scale = np.asarray([v["train_scale"] for v in source["coefficients"]])
    intercept = float(source["intercept"])
    require(np.isfinite(np.r_[coef, mean, scale, intercept]).all() and (scale > 0).all(), "invalid source parameters")
    pipeline = joblib.load(A2 / "r2/R2_pipeline.joblib")
    require(set(pipeline) == {"scaler", "model", "feature_names"} and list(pipeline["feature_names"]) == list(FORM), "source pipeline layout differs")
    require(np.array_equal(pipeline["scaler"].mean_, mean) and np.array_equal(pipeline["scaler"].scale_, scale)
            and np.array_equal(pipeline["model"].coef_, coef.reshape(1, -1))
            and np.array_equal(pipeline["model"].intercept_, [intercept])
            and np.array_equal(pipeline["model"].classes_, [0, 1]), "source saved parameters/direction differ")
    target_validation = np.load(TRANSFER / "target_arrays.npz", allow_pickle=False)
    transfer_predictions = rows(TRANSFER / "validation_predictions.csv.gz")
    previous_transfer = json.loads((TRANSFER / "results.json").read_text(encoding="utf-8"))
    require(previous_transfer["classifier_fits"] == 0 and previous_transfer["target_rows"] == 930, "zero-fit transfer reference differs")
    designs, labels, ids, baseline_scores, source_scores, audits = {}, {}, {}, {}, {}, {}
    for split, count, positive in (("train", 4482, 1121), ("validation", 930, 210)):
        raw = rows(OLD / (split + ".csv.gz"))
        raw = [r for r in raw if r["has_thumbnail"].strip().lower() in ("true", "1", "1.0") and r["publish_date"] < "2026-10-30"]
        metadata = rows(RF / (split + "_metadata.csv.gz"))
        predictions = rows(RF / (split + "_predictions.csv.gz"))
        ids[split] = [r["video_id"] for r in raw]
        y = np.asarray([float(r["views"]) > 4094 for r in raw], dtype=np.int8)
        labels[split] = np.load(RF / (split + "_labels.npy"), allow_pickle=False)
        require(len(raw) == len(metadata) == len(predictions) == len(set(ids[split])) == count
                and int(y.sum()) == positive and np.array_equal(y, labels[split]), "frozen cohort/labels differ")
        require(ids[split] == [r["video_id"] for r in metadata] == [r["video_id"] for r in predictions]
                and np.array_equal(y, [int(r["label"]) for r in metadata])
                and np.array_equal(y, [int(r["label"]) for r in predictions]), "ID/label order differs")
        require([normalized(r["title"]) for r in raw] == [r["normalized_title"] for r in metadata], "normalized title identity differs")
        x = np.asarray([title_form(r["title"]) for r in raw], dtype=np.float64)
        stored = np.asarray([[float(r[f]) for f in FORM] for r in raw])
        feature_error = float(np.max(np.abs(x-stored)))
        require(feature_error <= 1e-12 and np.isfinite(x).all(), "Unicode/stored forms differ")
        forward_replay = ((x-mean)/scale) @ coef + intercept
        if split == "validation":
            require(ids[split] == [r["video_id"] for r in transfer_predictions]
                    and np.array_equal(y, target_validation["labels"]), "previous transfer alignment differs")
            require(float(np.max(np.abs(x-target_validation["features"]))) <= 1e-12, "previous transfer features differ")
            source_scores[split] = target_validation["scores"]
            score_error = float(np.max(np.abs(source_scores[split]-forward_replay)))
            require(score_error <= 1e-12 and float(np.max(np.abs(source_scores[split]-np.asarray(
                [float(r["R2_transfer_score"]) for r in transfer_predictions])))) <= 1e-12, "previous source-score replay differs")
        else:
            source_scores[split] = forward_replay
            score_error = 0.0
        b = sparse.load_npz(RF / (split + "_B.npz")).tocsr()
        require(b.shape == (count, 12) and b.dtype == np.float32 and np.isfinite(b.data).all(), "frozen background differs")
        baseline_scores[split] = np.asarray([float(r["RF_B_score"]) for r in predictions])
        baseline_replay = baseline.predict_proba(b)[:, 1]
        baseline_error = float(np.max(np.abs(baseline_replay-baseline_scores[split])))
        require(baseline_error <= 1e-12, "baseline prediction replay differs; no refit permitted")
        for key, value in metrics(y, baseline_scores[split]).items():
            require(abs(value-old_results["models"]["RF_B"][split][key]) <= 1e-12, "baseline saved metric differs")
        designs[split] = sparse.hstack((b, sparse.csr_matrix(source_scores[split].astype(np.float32).reshape(-1, 1))), format="csr")
        require(designs[split].shape == (count, 13) and designs[split].dtype == np.float32
                and (designs[split][:, :12] != b).nnz == 0, "background values changed when appending score")
        sparse.save_npz(ROOT / (split + "_BS.npz"), designs[split])
        np.savez(ROOT / (split + "_source_score.npz"), raw_forms=x, labels=y, source_score=source_scores[split])
        with gzip.open(ROOT / (split + "_metadata.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("video_id", "normalized_title", "label", "source_score_float64"))
            writer.writerows(zip(ids[split], [r["normalized_title"] for r in metadata], y.tolist(), source_scores[split]))
        audits[split] = dict(rows=count, positives=positive, form_max_error=feature_error,
            previous_source_score_max_error=score_error, baseline_score_max_error=baseline_error,
            source_float32_conversion_max_error=float(np.max(np.abs(source_scores[split]-source_scores[split].astype(np.float32).astype(np.float64)))))
        checkpoint()
    require(not set(ids["train"]) & set(ids["validation"]), "train/validation ID overlap")
    json_new(ROOT / "alignment_audit.json", dict(environment=environment, splits=audits,
        baseline_fits=0, source_fits=0, scaler_fits=0, baseline_values_unchanged=True,
        interpretation="Target-supervised adaptation may learn inverse/nonmonotone score effects; not a new zero-shot forward result"))
    model = RandomForestClassifier(**RF_PARAMS)
    with (ROOT / "fit_ledger.jsonl").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "fit_start", "model": "RF_BS", "params": RF_PARAMS}) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    fit_tick = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with threadpool_limits(limits=2):
            model.fit(designs["train"], labels["train"])
    fit_seconds = time.monotonic()-fit_tick
    require(model.n_features_in_ == 13 and len(model.estimators_) == 100 and np.array_equal(model.classes_, [0, 1]), "fitted forest differs")
    with (ROOT / "fit_ledger.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "fit_end", "model": "RF_BS", "seconds": fit_seconds, "trees": 100}) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    joblib.dump(model, ROOT / "RF_BS.joblib", compress=3)
    new_scores = {split: model.predict_proba(designs[split])[:, 1] for split in designs}
    reports = {"RF_B": {s: metrics(labels[s], baseline_scores[s]) for s in designs},
               "RF_BS": {s: metrics(labels[s], new_scores[s]) for s in designs}}
    for report in reports.values():
        report["train_validation_gap"] = {key: report["train"][key]-report["validation"][key] for key in ("AP", "AUC")}
    for split in designs:
        with gzip.open(ROOT / (split + "_predictions.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("video_id", "label", "RF_B_score", "RF_BS_score"))
            writer.writerows(zip(ids[split], labels[split].tolist(), baseline_scores[split], new_scores[split]))
    checkpoint()
    boot = np.load(A2 / "youtube_tag_control_20261127/bootstrap.npz", allow_pickle=False)
    draws = boot["draws"]
    require(draws.shape == (1000, 930) and draws.dtype == np.int32 and draws.min() >= 0 and draws.max() < 930,
            "frozen bootstrap draws differ")
    ap, valid = np.full((1000, 2), np.nan), np.zeros(1000, dtype=bool)
    for index, draw in enumerate(draws):
        y = labels["validation"][draw]
        if np.unique(y).size == 2:
            valid[index] = True
            ap[index, 0] = average_precision_score(y, baseline_scores["validation"][draw])
            ap[index, 1] = average_precision_score(y, new_scores["validation"][draw])
    require(np.array_equal(valid, boot["valid"]), "draw validity differs")
    delta = ap[:, 1]-ap[:, 0]
    interval = np.quantile(delta[valid], [.025, .975], method="linear").tolist()
    np.savez(ROOT / "bootstrap_results.npz", ap=ap, delta_ap=delta, valid=valid)
    json_new(ROOT / "fingerprints_after.json", fingerprints())
    json_new(ROOT / "read_ledger.json", dict(reads=sorted(READS), test_sample_data_opened=False))
    disk = checkpoint()
    result = dict(status="completed", environment=environment, classifier_fits=1, baseline_fits=0,
        source_fits=0, scaler_fits=0, models=reports, counts={s: len(ids[s]) for s in ids},
        dimensions={"B": 12, "BS": 13}, primary="validation AP RF_BS minus fixed RF_B",
        delta_AP=reports["RF_BS"]["validation"]["AP"]-reports["RF_B"]["validation"]["AP"],
        bootstrap=dict(replicates=1000, valid=int(valid.sum()), invalid=int((~valid).sum()), ci95_linear=interval,
            unit="video", source_draw_archive_sha256=plan["input_sha256"]["youtube_tag_control_20261127/bootstrap.npz"]),
        practical_reference=.01, practical_reference_is_winner_selection=False,
        decision="increment supported for this adapted pipeline" if interval[0] > 0 else (
            "negative increment supported for this adapted pipeline" if interval[1] < 0 else "uncertain increment"),
        fit_seconds=fit_seconds, total_seconds=time.monotonic()-tick, disk_bytes_before_result=disk,
        stop="one fixed RF_BS fit completed; stop for every outcome without tuning or further model selection",
        limitations=plan["limitations"], finished_utc=datetime.now(timezone.utc).isoformat())
    json_new(ROOT / "results.json", result)
    checkpoint()
    print(json.dumps({key: result[key] for key in ("status", "classifier_fits", "delta_AP", "bootstrap", "fit_seconds", "total_seconds")}))


if __name__ == "__main__":
    main()
