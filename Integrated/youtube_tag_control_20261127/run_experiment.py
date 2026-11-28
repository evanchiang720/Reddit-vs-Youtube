"""One frozen train/validation tag-control experiment; never use a test set."""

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
ROOT = Path(__file__).resolve().parent
A2 = ROOT.parent
SOURCES = {key: A2 / "transfer_r2_20261127/inputs/Youtube/prepared" / (key + ".csv.gz")
           for key in ("train", "validation")}
FEATURES = ("log_length", "digit_fraction", "punctuation_fraction", "has_question",
            "has_exclamation", "has_ellipsis", "has_bracket")
TAG_PATTERN = re.compile(r"^(?:【([^【】\[\]「」]{1,45})】|\[([^【】\[\]「」]{1,45})\]|「([^【】\[\]「」]{1,45})」)")
READ_LEDGER = set()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def guard(event, args):
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise PermissionError("network and subprocess access are disabled")
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR)))
        if writing:
            require(path.is_relative_to(ROOT), "write outside experiment directory: " + str(path))
        elif path.suffix.lower() in (".csv", ".gz", ".npy", ".npz", ".joblib"):
            require(path in SOURCES.values() or path.is_relative_to(ROOT), "blocked dataset: " + str(path))
            READ_LEDGER.add(str(path))


import joblib
import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

sys.addaudithook(guard)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def now():
    return datetime.now(timezone.utc).isoformat()


def normalize(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def tag(title):
    match = TAG_PATTERN.match(normalize(title))
    if not match:
        return None
    result = next(value for value in match.groups() if value is not None).strip()
    return result or None


def forms(title):
    compact = "".join(c for c in unicodedata.normalize("NFKC", title) if not c.isspace())
    kinds = [unicodedata.category(c) for c in compact]
    denominator = max(len(compact), 1)
    return (math.log1p(len(compact)), kinds.count("Nd") / denominator,
            sum(c.startswith("P") for c in kinds) / denominator,
            int("?" in compact), int("!" in compact), int("..." in compact),
            int(any(c in ("Ps", "Pe") for c in kinds)))


def metrics(y, score):
    return {"AP": float(average_precision_score(y, score)),
            "AUC": float(roc_auc_score(y, score))}


def main():
    started = time.monotonic()
    plan_path = ROOT / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    require(plan["status"] == "frozen", "plan must be frozen")
    require(plan["classifier_fit_limit"] == 2, "fit authorization must equal two")
    require(plan["bootstrap"] == {"replicates": 1000, "seed": 20261124}, "bootstrap config changed")
    require(plan["budgets"]["fit_seconds_soft"] == 600 and plan["budgets"]["total_seconds_soft"] == 7200,
            "budget changed")
    environment = {"python": sys.version.split()[0], "unicode": unicodedata.unidata_version,
                   "sklearn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__}
    require(environment == {"python": "3.12.15", "unicode": "15.0.0", "sklearn": "1.9.1",
                            "numpy": "2.5.3", "scipy": "1.18.1"}, "runtime mismatch: " + str(environment))
    require(sha(Path(__file__).resolve()) == plan["script_sha256"], "runner fingerprint mismatch")
    protected = {A2 / key: value for key, value in plan["protected_sha256"].items()}
    expected_inputs = {SOURCES[key]: plan["input_sha256"][key] for key in SOURCES}
    for path, expected in expected_inputs.items():
        require(plan["source_sha256"][path.relative_to(A2).as_posix()] == expected, "source hash declarations differ")
    frozen = {**protected, **expected_inputs, plan_path: sha(plan_path), Path(__file__).resolve(): plan["script_sha256"]}

    def fingerprints():
        values = {str(path.relative_to(A2)): sha(path) for path in frozen}
        require(all(values[str(path.relative_to(A2))] == expected for path, expected in frozen.items()),
                "frozen fingerprint changed")
        return values

    before = fingerprints()
    # this durable marker makes every attempt single-use, including failed attempts
    json_new(ROOT / "run_started.json", {"started_utc": now(), "pid": os.getpid(), "fingerprints": before})
    json_new(ROOT / "fingerprints_before.json", before)
    ledger = ROOT / "fit_ledger.jsonl"

    def checkpoint():
        require(time.monotonic() - started <= 7200, "total soft budget exceeded; do not retry")

    def log_fit(event):
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    rows = {}
    for split, path in SOURCES.items():
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            all_rows = list(csv.DictReader(stream))
        rows[split] = [r for r in all_rows if r["has_thumbnail"].strip().lower() in ("true", "1", "1.0")
                       and r["publish_date"] < "2026-10-30"]
    ids = {s: [r["video_id"] for r in rr] for s, rr in rows.items()}
    labels = {s: np.array([float(r["views"]) > 4094 for r in rr], dtype=np.int8) for s, rr in rows.items()}
    for s, count, positive in (("train", 4482, 1121), ("validation", 930, 210)):
        require(len(rows[s]) == count and len(set(ids[s])) == count and int(labels[s].sum()) == positive,
                s + " cohort mismatch")
    require(not set(ids["train"]) & set(ids["validation"]), "video leakage")
    titles = {s: [normalize(r["title"]) for r in rr] for s, rr in rows.items()}
    require(not set(titles["train"]) & set(titles["validation"]), "normalized title leakage")
    form = {s: np.array([forms(r["title"]) for r in rr], dtype=np.float64) for s, rr in rows.items()}
    form_errors = {}
    for s, rr in rows.items():
        stored = np.array([[float(r[f]) for f in FEATURES] for r in rr], dtype=np.float64)
        form_errors[s] = float(np.max(np.abs(stored - form[s])))
        require(np.isfinite(stored).all() and np.array_equal(stored, form[s]), "stored Unicode form mismatch")
    tags = {s: [tag(r["title"]) for r in rr] for s, rr in rows.items()}
    frequencies = Counter(t for t in tags["train"] if t is not None)
    frequent = sorted(t for t, count in frequencies.items() if count >= 20)
    require(len(frequent) == 26, "frequent tag count changed")
    tag_to_group = {t: "F%03d" % i for i, t in enumerate(frequent)}
    groups = {s: ["NO_TAG" if t is None else tag_to_group.get(t, "OTHER") for t in tt] for s, tt in tags.items()}
    group_counts = {}
    for s, expected in (("train", (3128, 507, 847)), ("validation", (650, 96, 184))):
        counter = Counter(groups[s])
        actual = (sum(v for k, v in counter.items() if k.startswith("F")), counter["OTHER"], counter["NO_TAG"])
        require(actual == expected, s + " tag partition mismatch: " + str(actual))
        group_counts[s] = dict(counter)
    json_new(ROOT / "cohort_audit.json", {"environment": environment, "counts": {s: len(v) for s, v in rows.items()},
             "positive_counts": {s: int(y.sum()) for s, y in labels.items()}, "form_errors": form_errors,
             "tag_frequencies_train": dict(frequencies), "tag_to_group": tag_to_group, "group_counts": group_counts})
    checkpoint()
    years = {s: np.array([int(r["year"]) for r in rr]).reshape(-1, 1) for s, rr in rows.items()}
    weekdays = {s: np.array([int(r["weekday"]) for r in rr]) for s, rr in rows.items()}
    duration = {s: np.log1p(np.array([float(r["duration_seconds"]) for r in rr])).reshape(-1, 1) for s, rr in rows.items()}
    for s in rows:
        require(np.isfinite(duration[s]).all() and np.all((weekdays[s] >= 0) & (weekdays[s] <= 6)), "invalid context")
        for i, r in enumerate(rows[s]):
            dt = datetime.strptime(r["publish_date"], "%Y-%m-%d")
            require(dt.year == years[s][i, 0] and dt.weekday() == weekdays[s][i], "date context mismatch")
    year_encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float64)
    tag_encoder = OneHotEncoder(categories=[list(tag_to_group.values()) + ["OTHER", "NO_TAG"]], handle_unknown="error", dtype=np.float64)
    duration_scaler, form_scaler = StandardScaler(), StandardScaler()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5, max_df=1.0,
                    max_features=10000, norm="l2", use_idf=True, smooth_idf=True, lowercase=False,
                    dtype=np.float64, sublinear_tf=False)
    year_encoder.fit(years["train"])
    tag_encoder.fit(np.array(groups["train"]).reshape(-1, 1))
    duration_scaler.fit(duration["train"])
    form_scaler.fit(form["train"])
    vectorizer.fit(titles["train"])
    matrices = {}
    for s in rows:
        angle = 2 * np.pi * weekdays[s] / 7
        context = sparse.hstack([year_encoder.transform(years[s]),
                 sparse.csr_matrix(np.column_stack((np.sin(angle), np.cos(angle)))),
                 sparse.csr_matrix(duration_scaler.transform(duration[s]))], format="csr")
        tagged = tag_encoder.transform(np.array(groups[s]).reshape(-1, 1))
        matrices[s] = {"B_tag": sparse.hstack([context, tagged], format="csr"),
                       "BT_tag": sparse.hstack([context, tagged, sparse.csr_matrix(form_scaler.transform(form[s])),
                                                 vectorizer.transform(titles[s])], format="csr")}
        for model_name, matrix in matrices[s].items():
            require(np.isfinite(matrix.data).all(), "nonfinite design matrix")
            sparse.save_npz(ROOT / (s + "_" + model_name + ".npz"), matrix)
        np.save(ROOT / (s + "_labels.npy"), labels[s], allow_pickle=False)
        with gzip.open(ROOT / (s + "_metadata.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["video_id", "normalized_title", "parsed_tag", "mapped_group", "label"])
            writer.writerows(zip(ids[s], titles[s], [t or "" for t in tags[s]], groups[s], labels[s].tolist()))
    joblib.dump({"year_encoder": year_encoder, "tag_encoder": tag_encoder, "duration_scaler": duration_scaler,
                "form_scaler": form_scaler, "tfidf": vectorizer, "tag_to_group": tag_to_group}, ROOT / "preprocessing.joblib")
    checkpoint()
    fit_seconds = 0.0
    scores, reports = {}, {}
    for model_name in ("B_tag", "BT_tag"):
        require(fit_seconds < 600, "aggregate fit soft budget exhausted; do not retry")
        checkpoint()
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4,
                    fit_intercept=True, class_weight=None, l1_ratio=0.0)
        log_fit({"event": "fit_start", "model": model_name, "utc": now(), "params": model.get_params()})
        tick = time.monotonic()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with threadpool_limits(limits=2):
                    model.fit(matrices["train"][model_name], labels["train"])
        except BaseException as exc:
            log_fit({"event": "fit_failed", "model": model_name, "utc": now(), "error": repr(exc),
                     "seconds": time.monotonic() - tick})
            raise
        elapsed = time.monotonic() - tick
        fit_seconds += elapsed
        log_fit({"event": "fit_end", "model": model_name, "utc": now(), "seconds": elapsed,
                 "n_iter": model.n_iter_.tolist()})
        require(int(model.n_iter_.max()) < 1000 and fit_seconds <= 600, "fit convergence/budget gate failed; do not retry")
        checkpoint()
        joblib.dump(model, ROOT / (model_name + ".joblib"))
        np.savez(ROOT / (model_name + "_parameters.npz"), coef=model.coef_, intercept=model.intercept_)
        scores[model_name] = {s: model.decision_function(matrices[s][model_name]) for s in rows}
        reports[model_name] = {s: metrics(labels[s], scores[model_name][s]) for s in rows}
        reports[model_name]["train_validation_gap"] = {m: reports[model_name]["train"][m] - reports[model_name]["validation"][m] for m in ("AP", "AUC")}
    for s in rows:
        with gzip.open(ROOT / (s + "_predictions.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["video_id", "label", "B_tag_score", "BT_tag_score"])
            writer.writerows(zip(ids[s], labels[s].tolist(), scores["B_tag"][s], scores["BT_tag"][s]))
    rng = np.random.Generator(np.random.PCG64(20261124))
    y = labels["validation"]
    draws = rng.integers(0, len(y), size=(1000, len(y)), dtype=np.int32)
    ap = np.full((1000, 2), np.nan)
    valid = np.zeros(1000, dtype=bool)
    for i, draw in enumerate(draws):
        checkpoint()
        if np.unique(y[draw]).size != 2:
            continue
        valid[i] = True
        for j, name in enumerate(("B_tag", "BT_tag")):
            ap[i, j] = average_precision_score(y[draw], scores[name]["validation"][draw])
    delta = ap[:, 1] - ap[:, 0]
    require(valid.any(), "no valid bootstrap draws")
    np.savez(ROOT / "bootstrap.npz", draws=draws, ap=ap, delta_ap=delta, valid=valid)
    after = fingerprints()
    json_new(ROOT / "fingerprints_after.json", after)
    events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    require([e["event"] for e in events] == ["fit_start", "fit_end", "fit_start", "fit_end"], "unexpected fit ledger")
    source_reads = sorted(p for p in READ_LEDGER if not Path(p).is_relative_to(ROOT))
    require(set(source_reads) == {str(p) for p in SOURCES.values()}, "unexpected source dataset reads")
    result = {"status": "completed", "models": reports, "primary": "validation AP BT_tag minus B_tag",
              "delta_AP": reports["BT_tag"]["validation"]["AP"] - reports["B_tag"]["validation"]["AP"],
              "bootstrap": {"replicates": 1000, "seed": 20261124, "valid": int(valid.sum()),
                  "invalid": int((~valid).sum()), "ci95_linear": np.quantile(delta[valid], [.025, .975], method="linear").tolist()},
              "practical_reference": .01, "practical_reference_is_significance_threshold": False,
              "counts": {s: len(v) for s, v in rows.items()}, "dimensions": {n: matrices["train"][n].shape[1] for n in scores},
              "fit_counts": {"classifiers": 2, "scalers": 2, "categorical_encoders": 2, "tfidf": 1},
              "fit_seconds": fit_seconds, "total_seconds": time.monotonic() - started,
              "source_dataset_reads": source_reads, "other_source_datasets_opened": 0,
              "limitations": ["previously exposed validation: exploratory", "paired-video bootstrap does not model shared-series dependence",
                              "tag control is not causal identity decomposition", "soft budgets checked between operations; fits are not interrupted"],
              "finished_utc": now()}
    checkpoint()
    # publish the completion record last without replacing any existing artifact
    temp = ROOT / "results.pending.json"
    json_new(temp, result)
    os.link(temp, ROOT / "results.json")
    temp.unlink()
    print(json.dumps({"status": result["status"], "classifiers_fit": 2, "delta_AP": result["delta_AP"],
                      "ci95": result["bootstrap"]["ci95_linear"], "other_source_datasets_opened": 0}))


if __name__ == "__main__":
    main()
