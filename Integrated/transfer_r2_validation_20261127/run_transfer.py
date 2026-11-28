"""One exploratory frozen R2 score on exposed YouTube validation; no fitting."""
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
sys.dont_write_bytecode = True
import joblib
import numpy as np
import scipy
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
A2 = ROOT.parent
ENV = (A2 / ".venv-semantic").resolve()
DATA_SUFFIXES = {".csv", ".gz", ".npy", ".npz", ".joblib", ".pkl", ".parquet", ".zip", ".jpg", ".png", ".webp"}
FEATURES = ("log_length", "digit_fraction", "punctuation_fraction", "has_question",
            "has_exclamation", "has_ellipsis", "has_bracket")
INPUT_NAMES = ("r2/results.json", "r2/R2_pipeline.joblib", "prepared/validation.csv.gz",
    "r2/validation_predictions.csv.gz", "transfer_r2_20261127/transfer_r2.py",
    "transfer_r2_20261127/plan.json", "transfer_r2_20261127/audit.json", "transfer_r2_20261127/window_context.json",
    "transfer_r2_20261127/inputs/Youtube/prepared/validation.csv.gz",
    "transfer_r2_20261127/inputs/Youtube/final_test/results.json",
    "youtube_tag_control_20261127/validation_metadata.csv.gz",
    "youtube_tag_control_20261127/validation_labels.npy", "youtube_tag_control_20261127/bootstrap.npz",
    "youtube_tag_control_20261127/results.json", "youtube_tag_control_20261127/plan.json")
INPUTS = {A2 / name for name in INPUT_NAMES}
PROTECTED, READS = set(), set()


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
            require(path.is_relative_to(ROOT), "write outside current transfer")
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


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def title_key(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def title_form(title):
    compact = "".join(c for c in unicodedata.normalize("NFKC", title) if not c.isspace())
    kinds = [unicodedata.category(c) for c in compact]
    denominator = max(len(compact), 1)
    return (math.log1p(len(compact)), kinds.count("Nd") / denominator,
        sum(c.startswith("P") for c in kinds) / denominator,
        int("?" in compact), int("!" in compact), int("..." in compact),
        int(any(c in ("Ps", "Pe") for c in kinds)))


def forms(rows):
    matrix = np.asarray([title_form(row["title"]) for row in rows], dtype=np.float64)
    stored = np.asarray([[float(row[name]) for name in FEATURES] for row in rows], dtype=np.float64)
    error = float(np.max(np.abs(stored - matrix)))
    require(matrix.shape == (len(rows), 7) and np.isfinite(matrix).all() and error <= 1e-12,
            "saved Unicode feature mismatch")
    return matrix, error


def main():
    tick = time.monotonic()
    plan_path = ROOT / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    require(plan["status"] == "frozen" and plan["classifier_fit_limit"] == 0 and plan["target_score_runs"] == 1,
            "frozen authorization mismatch")
    require(plan["budgets"] == {"process_seconds_hard": 300, "disk_bytes": 16 * 1024**2}, "budget changed")
    require(plan["bootstrap"] == {"replicates": 1000, "unit": "video", "seed": 20261124}, "bootstrap changed")
    environment = dict(python=sys.version.split()[0], unicode=unicodedata.unidata_version,
        sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)
    require(environment == plan["environment"], "environment differs")
    declared = {A2 / key: value for key, value in plan["input_sha256"].items()}
    require(set(declared) == INPUTS, "input allowlist differs")
    PROTECTED.update(A2 / key for key in plan["protected_sha256"])
    frozen = {**declared, **{A2 / key: value for key, value in plan["protected_sha256"].items()},
              ROOT / "run_transfer.py": plan["script_sha256"], ROOT / "supervise.py": plan["supervisor_sha256"],
              plan_path: sha(plan_path)}

    def fingerprints():
        actual = {path.relative_to(A2).as_posix(): sha(path) for path in frozen}
        require(all(actual[path.relative_to(A2).as_posix()] == value for path, value in frozen.items()), "frozen bytes changed")
        return actual

    def checkpoint():
        require(time.monotonic()-tick < 300, "time budget exhausted")
        disk = sum(path.stat().st_size for path in ROOT.rglob("*") if path.is_file())
        require(disk <= 16 * 1024**2, "transfer disk budget exceeded")
        return disk

    before = fingerprints()
    json_new(ROOT / "run_started.json", dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid()))
    json_new(ROOT / "fingerprints_before.json", before)
    source = json.loads((A2 / "r2/results.json").read_text(encoding="utf-8"))
    require(source["features"] == list(FEATURES), "source feature order differs")
    entries = source["coefficients"]
    require([entry["feature"] for entry in entries] == list(FEATURES), "coefficient order differs")
    coef = np.asarray([entry["standardized_coefficient"] for entry in entries])
    mean = np.asarray([entry["train_mean"] for entry in entries])
    scale = np.asarray([entry["train_scale"] for entry in entries])
    intercept = float(source["intercept"])
    require(np.isfinite(np.r_[coef, mean, scale, intercept]).all() and (scale > 0).all(), "invalid frozen parameters")
    pipeline = joblib.load(A2 / "r2/R2_pipeline.joblib")
    require(set(pipeline) == {"scaler", "model", "feature_names"} and list(pipeline["feature_names"]) == list(FEATURES),
            "source saved pipeline layout differs")
    require(np.array_equal(pipeline["scaler"].mean_, mean) and np.array_equal(pipeline["scaler"].scale_, scale)
            and np.array_equal(pipeline["model"].coef_, coef.reshape(1, -1))
            and np.array_equal(pipeline["model"].intercept_, [intercept]), "source JSON/pipeline parameters differ")
    require(np.array_equal(pipeline["model"].classes_, [0, 1]), "source positive direction differs")
    source_rows = read_rows(A2 / "prepared/validation.csv.gz")
    source_saved = read_rows(A2 / "r2/validation_predictions.csv.gz")
    require(len(source_rows) == len(source_saved) == 17405, "source replay size differs")
    require(all((a["post_id"], a["group_id"], a["label"]) == (b["post_id"], b["group_id"], b["label"])
                for a, b in zip(source_rows, source_saved)), "source identity/order mismatch")
    sx, source_form_error = forms(source_rows)
    replay = ((sx-mean)/scale) @ coef + intercept
    reference = np.asarray([float(row["R2_score"]) for row in source_saved])
    source_score_error = float(np.max(np.abs(replay-reference)))
    require(source_score_error <= 1e-12, "source frozen score replay mismatch")
    sy = np.asarray([int(row["label"]) for row in source_rows])
    source_ap = float(average_precision_score(sy, replay))
    require(abs(source_ap-source["metrics"]["validation"]["pooled_ap"]) <= 1e-12, "source AP mismatch")
    checkpoint()
    target_rows = read_rows(A2 / "transfer_r2_20261127/inputs/Youtube/prepared/validation.csv.gz")
    target_rows = [row for row in target_rows if row["has_thumbnail"].strip().lower() in ("true", "1", "1.0")
                   and row["publish_date"] < "2026-10-30"]
    metadata = read_rows(A2 / "youtube_tag_control_20261127/validation_metadata.csv.gz")
    labels = np.load(A2 / "youtube_tag_control_20261127/validation_labels.npy", allow_pickle=False)
    ids = [row["video_id"] for row in target_rows]
    y = np.asarray([float(row["views"]) > 4094 for row in target_rows], dtype=np.int8)
    require(len(ids) == len(set(ids)) == len(metadata) == len(labels) == 930 and int(y.sum()) == 210,
            "target cohort mismatch")
    require(ids == [row["video_id"] for row in metadata] and np.array_equal(y, labels)
            and np.array_equal(y, [int(row["label"]) for row in metadata]), "target identity/label order differs")
    require([title_key(row["title"]) for row in target_rows] == [row["normalized_title"] for row in metadata],
            "target normalized title identities differ")
    tx, target_form_error = forms(target_rows)
    z = (tx-mean)/scale
    # frozen source direction is used exactly once, without calibration, clipping or flipping
    score = z @ coef + intercept
    require(np.isfinite(score).all(), "nonfinite transferred score")
    target_ap = float(average_precision_score(y, score))
    target_auc = float(roc_auc_score(y, score))
    constant_ap = float(y.mean())
    np.savez(ROOT / "target_arrays.npz", features=tx, source_z=z, labels=y, scores=score)
    with gzip.open(ROOT / "validation_predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("video_id", "normalized_title", "label", "R2_transfer_score"))
        writer.writerows(zip(ids, [row["normalized_title"] for row in metadata], y.tolist(), score))
    boot = np.load(A2 / "youtube_tag_control_20261127/bootstrap.npz", allow_pickle=False)
    draws = boot["draws"]
    tag_result = json.loads((A2 / "youtube_tag_control_20261127/results.json").read_text(encoding="utf-8"))
    require(tag_result["counts"]["validation"] == 930 and tag_result["bootstrap"]["seed"] == 20261124
            and tag_result["bootstrap"]["replicates"] == 1000, "draw provenance differs")
    require(draws.shape == (1000, 930) and draws.dtype == np.int32 and draws.min() >= 0 and draws.max() < 930,
            "draw shape/index differs")
    aps, constants = np.full(1000, np.nan), np.full(1000, np.nan)
    valid = np.zeros(1000, dtype=bool)
    for index, draw in enumerate(draws):
        yy = y[draw]
        if np.unique(yy).size == 2:
            valid[index] = True
            aps[index] = average_precision_score(yy, score[draw])
            constants[index] = yy.mean()
    require(np.array_equal(valid, boot["valid"]), "draw validity differs")
    delta = aps-constants
    interval = np.quantile(delta[valid], [.025, .975], method="linear").tolist()
    np.savez(ROOT / "bootstrap_results.npz", ap=aps, constant_ap=constants, delta_ap=delta, valid=valid)
    old = json.loads((A2 / "transfer_r2_20261127/inputs/Youtube/final_test/results.json").read_text(encoding="utf-8"))
    require(old["counts"]["validation"] == 930 and old["train_q75_views"] == 4094,
            "historical form-only reference mismatch")
    local_reference = float(old["primary_models"]["R2_form_only"]["validation"]["ap"])
    require(abs(local_reference-.30876865558109245) <= 1e-12, "historical reference differs")
    json_new(ROOT / "alignment_audit.json", dict(environment=environment,
        source=dict(rows=17405, score_max_error=source_score_error, forms_max_error=source_form_error, AP=source_ap,
                    parameters_match_saved_pipeline=True),
        target=dict(rows=930, positives=210, form_max_error=target_form_error, labels_and_ID_order_match=True),
        target_score_runs=1, classifier_fits=0, scaler_fits=0,
        source_z_shift={name: dict(mean=float(z[:, i].mean()), median=float(np.median(z[:, i])),
            q05=float(np.quantile(z[:, i], .05)), q95=float(np.quantile(z[:, i], .95)),
            fraction_abs_z_gt3=float(np.mean(np.abs(z[:, i]) > 3))) for i, name in enumerate(FEATURES)},
        window_status="unknown; old needs_window_confirmation preserved; this separately authorized descriptive score is not confirmation"))
    json_new(ROOT / "fingerprints_after.json", fingerprints())
    json_new(ROOT / "read_ledger.json", dict(reads=sorted(READS), test_sample_data_opened=False,
        note="Historical summary JSON used only for local seven-form validation AP; no target train/test samples read"))
    disk = checkpoint()
    result = dict(status="completed", environment=environment, classifier_fits=0, scaler_fits=0, target_score_runs=1,
        source_validation_AP=source_ap, target_rows=930, target_positives=210, target_AP=target_ap,
        target_AUC=target_auc, constant_AP=constant_ap, delta_AP_vs_constant=target_ap-constant_ap,
        bootstrap=dict(replicates=1000, valid=int(valid.sum()), invalid=int((~valid).sum()),
            ci95_linear=interval, source_draws_sha256=plan["input_sha256"]["youtube_tag_control_20261127/bootstrap.npz"]),
        target_local_form_only_historical_validation_AP=local_reference,
        decision="forward signal supported on this cohort" if interval[0] > 0 else (
            "below constant on this cohort" if interval[1] < 0 else "uncertain forward signal on this cohort"),
        no_followup="stop regardless of outcome; no score flipping, tuning, calibration, reverse transfer or new fits",
        limitations=plan["limitations"], total_seconds=time.monotonic()-tick, disk_bytes_before_result=disk,
        finished_utc=datetime.now(timezone.utc).isoformat())
    json_new(ROOT / "results.json", result)
    checkpoint()
    print(json.dumps({key: result[key] for key in ("status", "target_AP", "target_AUC", "constant_AP", "delta_AP_vs_constant", "bootstrap", "total_seconds")}))


if __name__ == "__main__":
    main()
