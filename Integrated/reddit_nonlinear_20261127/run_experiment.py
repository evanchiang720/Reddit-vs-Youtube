"""Two frozen random-forest comparisons on original Reddit train/validation."""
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
INPUTS = {A2 / p for p in ("prepared/train.csv.gz", "prepared/validation.csv.gz", "prepared/manifest.json",
    "round1/preprocessing.joblib", "round1/R0_model.joblib", "round1/R1_model.joblib",
    "round1/validation_predictions.csv.gz", "round1/results.json")}
RF_PARAMS = dict(n_estimators=100, max_depth=12, min_samples_leaf=20, max_features=1.0,
    bootstrap=True, class_weight=None, n_jobs=2, random_state=20261124)
NAMES = ("LR_R0", "LR_R1", "RF_B", "RF_BT")
READS = set()
PROTECTED_READS = set()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def guard(event, args):
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise PermissionError("network and subprocess access disabled in experiment")
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR)))
        if writing:
            require(path.is_relative_to(ROOT), "write outside experiment directory")
        elif path.suffix.lower() in (".csv", ".gz", ".npy", ".npz", ".joblib", ".pkl", ".parquet",
                                    ".zip", ".bz2", ".xz", ".jpg", ".jpeg", ".png", ".webp"):
            require(path in INPUTS or path.is_relative_to(ROOT), "blocked dataset: " + str(path))
            READS.add(str(path))
        elif path.is_relative_to(A2) and path.suffix.lower() == ".json":
            require(path in INPUTS or path in PROTECTED_READS or path.is_relative_to(ROOT), "blocked course JSON input")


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
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def normalized_title(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def categorical(rows):
    return np.asarray([[row["subreddit"], row["year"]] for row in rows], dtype=object)


def cyclic(rows):
    hour = np.asarray([int(row["hour"]) for row in rows], dtype=np.float64)
    weekday = np.asarray([int(row["weekday"]) for row in rows], dtype=np.float64)
    return sparse.csr_matrix(np.column_stack((np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                                              np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7))))


def metrics(rows, labels, scores):
    require(np.isfinite(scores).all(), "nonfinite scores")
    communities = np.array([r["subreddit"] for r in rows])
    per = []
    for name in sorted(set(communities)):
        mask = communities == name
        y, s = labels[mask], scores[mask]
        two_class = np.unique(y).size == 2
        per.append(dict(community=str(name), posts=int(mask.sum()), positives=int(y.sum()),
            positive_fraction=float(y.mean()), two_class=two_class,
            ap=float(average_precision_score(y, s)) if two_class else None,
            roc_auc=float(roc_auc_score(y, s)) if two_class else None))
    valid = [r for r in per if r["two_class"]]
    return dict(posts=len(rows), positives=int(labels.sum()), positive_fraction=float(labels.mean()),
        pooled_ap=float(average_precision_score(labels, scores)), pooled_roc_auc=float(roc_auc_score(labels, scores)),
        macro_ap=float(np.mean([r["ap"] for r in valid])) if valid else None,
        macro_ap_communities=len(valid), total_communities=len(per),
        macro_ap_posts=sum(r["posts"] for r in valid), per_community=per)


def ap_order(scores):
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(scores) - 1]
    return order, ends


def weighted_ap(labels, weights, order, ends):
    # aggregate exact score ties before integrating precision over positive mass
    total_positive = float(np.dot(labels, weights))
    positive = np.cumsum(labels[order] * weights[order], dtype=np.float64)[ends]
    total = np.cumsum(weights[order], dtype=np.float64)[ends]
    precision = np.divide(positive, total, out=np.zeros_like(positive), where=total != 0)
    return float(np.dot(np.diff(np.r_[0.0, positive]), precision) / total_positive)


def main():
    started = time.monotonic()
    plan_path = ROOT / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    require(plan["status"] == "frozen" and plan["classifier_fit_limit"] == 2, "plan/authorization mismatch")
    require(plan["rf_params"] == RF_PARAMS, "forest parameters differ")
    require(plan["bootstrap"] == {"replicates": 1000, "seed": 20261124}, "bootstrap config differs")
    require(plan["budgets"] == {"process_seconds_hard": 900, "total_seconds_soft": 7200}, "budget differs")
    environment = dict(python=sys.version.split()[0], unicode=unicodedata.unidata_version,
        sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)
    require(environment == dict(python="3.12.15", unicode="15.0.0", sklearn="1.9.1", numpy="2.5.3", scipy="1.18.1"), "environment differs")
    declared = {A2 / k: v for k, v in plan["input_sha256"].items()}
    require(set(declared) == INPUTS, "input fingerprint allowlist differs")
    frozen = {**{A2 / k: v for k, v in plan["protected_sha256"].items()}, **declared,
        plan_path: sha(plan_path), Path(__file__).resolve(): plan["script_sha256"], ROOT / "supervise.py": plan["supervisor_sha256"]}
    PROTECTED_READS.update(A2 / k for k in plan["protected_sha256"])

    def fingerprints():
        actual = {str(p.relative_to(A2)): sha(p) for p in frozen}
        require(all(actual[str(p.relative_to(A2))] == h for p, h in frozen.items()), "frozen bytes changed")
        return actual

    def checkpoint():
        require(time.monotonic() - started <= 7200, "soft time budget exceeded; do not retry")

    before = fingerprints()
    json_new(ROOT / "run_started.json", {"utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()})
    json_new(ROOT / "fingerprints_before.json", before)
    manifest = json.loads((A2 / "prepared/manifest.json").read_text(encoding="utf-8"))
    thresholds = {r["community"]: r["q75_times_four"] for r in manifest["eligible_community_thresholds"]}
    rows, labels = {}, {}
    for split, count in (("train", 89473), ("validation", 17405)):
        path = A2 / "prepared" / (split + ".csv.gz")
        require(sha(path) == manifest["files"][path.name]["sha256"], "manifest dataset hash differs")
        rows[split] = read_rows(path)
        ids = [r["post_id"] for r in rows[split]]
        require(len(ids) == count and ids == sorted(ids) and len(set(ids)) == count, "post count/order differs")
        labels[split] = np.array([int(r["label"]) for r in rows[split]], dtype=np.int64)
        require(int(labels[split].sum()) == manifest["partition_summary"][split]["positive_records"], "positive count differs")
        for r in rows[split]:
            require(int(r["label"]) == int(4 * int(r["score"]) > thresholds[r["subreddit"]]), "q75 label differs")
            require(0 <= int(r["hour"]) < 24 and 0 <= int(r["weekday"]) < 7, "invalid cyclic input")
    for key in ("post_id", "group_id"):
        require(not {r[key] for r in rows["train"]} & {r[key] for r in rows["validation"]}, key + " split overlap")
    require(not {normalized_title(r["title"]) for r in rows["train"]} & {normalized_title(r["title"]) for r in rows["validation"]}, "title split overlap")
    preprocessing = joblib.load(A2 / "round1/preprocessing.joblib")
    matrices64 = {}
    for split in rows:
        context = sparse.hstack((preprocessing["encoder"].transform(categorical(rows[split])), cyclic(rows[split])), format="csr")
        text = preprocessing["vectorizer"].transform([normalized_title(r["title"]) for r in rows[split]])
        matrices64[split] = {"B": context, "BT": sparse.hstack((context, text), format="csr")}
        require(context.shape[1] == 26 and text.shape[1] == 7251, "frozen representation dimensions differ")
        require(all(x.dtype == np.float64 and np.isfinite(x.data).all() for x in matrices64[split].values()), "invalid float64 representation")
    require(matrices64["train"]["BT"].nnz == 1024640, "train BT sparse pattern differs")
    checkpoint()
    scores = {s: {} for s in rows}
    for old_name, design in (("R0", "B"), ("R1", "BT")):
        model = joblib.load(A2 / "round1" / (old_name + "_model.joblib"))
        for s in rows:
            scores[s]["LR_" + old_name] = model.decision_function(matrices64[s][design])
    old_predictions = read_rows(A2 / "round1/validation_predictions.csv.gz")
    require(len(old_predictions) == len(rows["validation"]), "old prediction count differs")
    for r, old in zip(rows["validation"], old_predictions):
        require((r["post_id"], r["group_id"], r["subreddit"], r["label"]) ==
            (old["post_id"], old["group_id"], old["community"], old["label"]), "old prediction identity differs")
    errors = {}
    old_results = json.loads((A2 / "round1/results.json").read_text(encoding="utf-8"))
    for name in ("R0", "R1"):
        stored = np.array([float(r[name + "_score"]) for r in old_predictions])
        errors[name] = float(np.max(np.abs(stored - scores["validation"]["LR_" + name])))
        require(errors[name] <= 1e-12, "old LR decision replay differs")
        for split in rows:
            actual = metrics(rows[split], labels[split], scores[split]["LR_" + name])
            for metric in ("pooled_ap", "pooled_roc_auc", "macro_ap"):
                require(abs(actual[metric] - old_results["models"][name][split][metric]) <= 1e-12, "old LR metric replay differs")
    matrices = {s: {k: x.astype(np.float32).tocsr() for k, x in v.items()} for s, v in matrices64.items()}
    del matrices64
    for s in rows:
        for name in ("B", "BT"):
            sparse.save_npz(ROOT / (s + "_" + name + ".npz"), matrices[s][name])
        np.save(ROOT / (s + "_labels.npy"), labels[s], allow_pickle=False)
        with gzip.open(ROOT / (s + "_metadata.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["post_id", "group_id", "community", "label"])
            writer.writerows((r["post_id"], r["group_id"], r["subreddit"], r["label"]) for r in rows[s])
    groups = sorted({r["group_id"] for r in rows["validation"]}, key=int)
    require(len(groups) == 2480, "canonical validation group count differs")
    json_new(ROOT / "alignment_audit.json", {"environment": environment, "lr_replay_max_error": errors,
        "rows": {s: len(v) for s, v in rows.items()}, "validation_groups": 2480, "preprocessing_fits": 0,
        "frozen_preprocessing_keys": sorted(preprocessing), "rf_dtype": "float32", "lr_replay_dtype": "float64",
        "context_columns": 26, "text_columns": 7251, "train_BT_nnz": 1024640})
    del preprocessing
    ledger = ROOT / "fit_ledger.jsonl"

    def log(event):
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    fit_seconds = {}
    for design in ("B", "BT"):
        checkpoint()
        model = RandomForestClassifier(**RF_PARAMS)
        log({"event": "fit_start", "model": "RF_" + design, "utc": datetime.now(timezone.utc).isoformat(), "params": model.get_params()})
        tick = time.monotonic()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with threadpool_limits(limits=2):
                    model.fit(matrices["train"][design].tocsc(), labels["train"])
        except BaseException as exc:
            log({"event": "fit_failed", "model": "RF_" + design, "error": repr(exc), "seconds": time.monotonic() - tick})
            raise
        fit_seconds[design] = time.monotonic() - tick
        log({"event": "fit_end", "model": "RF_" + design, "seconds": fit_seconds[design], "trees": len(model.estimators_)})
        require(len(model.estimators_) == 100 and model.classes_.tolist() == [0, 1], "unexpected fitted forest")
        joblib.dump(model, ROOT / ("RF_" + design + ".joblib"), compress=3)
        checkpoint()
        for split in rows:
            scores[split]["RF_" + design] = model.predict_proba(matrices[split][design])[:, 1]
    reports = {}
    for name in NAMES:
        reports[name] = {s: metrics(rows[s], labels[s], scores[s][name]) for s in rows}
        reports[name]["train_validation_gap"] = {m: reports[name]["train"][m] - reports[name]["validation"][m]
            for m in ("pooled_ap", "pooled_roc_auc", "macro_ap")}
    for split in rows:
        with gzip.open(ROOT / (split + "_predictions.csv.gz"), "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["post_id", "group_id", "community", "label"] + [n + "_score" for n in NAMES])
            writer.writerows((r["post_id"], r["group_id"], r["subreddit"], r["label"],
                *(float(scores[split][n][i]) for n in NAMES)) for i, r in enumerate(rows[split]))
    group_to_index = {g: i for i, g in enumerate(groups)}
    codes = np.array([group_to_index[r["group_id"]] for r in rows["validation"]], dtype=np.int32)
    rng = np.random.Generator(np.random.PCG64(20261124))
    draws = rng.integers(0, 2480, size=(1000, 2480), dtype=np.int32)
    np.save(ROOT / "bootstrap_group_draws.npy", draws, allow_pickle=False)
    np.save(ROOT / "validation_group_codes.npy", codes, allow_pickle=False)
    json_new(ROOT / "bootstrap_groups.json", {"groups": groups, "order": "ascending canonical numeric group_id", "score_order": list(NAMES)})
    y = labels["validation"]
    orders = [ap_order(scores["validation"][name]) for name in NAMES]
    for j, name in enumerate(NAMES):
        require(abs(weighted_ap(y, np.ones(len(y)), *orders[j]) - reports[name]["validation"]["pooled_ap"]) <= 1e-12,
            "tie-aware weighted AP unit-weight check failed")
    ap = np.full((1000, 4), np.nan)
    valid = np.zeros(1000, dtype=bool)
    for i, draw in enumerate(draws):
        checkpoint()
        weights = np.bincount(draw, minlength=2480)[codes]
        pos = np.dot(y, weights)
        if pos == 0 or pos == weights.sum():
            continue
        valid[i] = True
        for j in range(4):
            ap[i, j] = weighted_ap(y, weights, *orders[j])
    delta = np.column_stack((ap[:, 3] - ap[:, 2], ap[:, 2] - ap[:, 0], ap[:, 3] - ap[:, 1]))
    require(valid.any(), "no valid group bootstrap draws")
    np.savez(ROOT / "bootstrap_results.npz", ap=ap, delta_ap=delta, valid=valid)
    json_new(ROOT / "fingerprints_after.json", fingerprints())
    events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    require([e["event"] for e in events] == ["fit_start", "fit_end", "fit_start", "fit_end"], "fit ledger differs")
    external_reads = {Path(p) for p in READS if not Path(p).is_relative_to(ROOT)}
    require(external_reads == {p for p in INPUTS if p.suffix != ".json"}, "dataset read ledger differs")
    json_new(ROOT / "read_ledger.json", {"external_dataset_reads": sorted(str(p.relative_to(A2)) for p in external_reads), "other_datasets_opened": 0})
    delta_order = ["RF_BT_minus_RF_B", "RF_B_minus_LR_R0", "RF_BT_minus_LR_R1"]
    point_ap = [reports[n]["validation"]["pooled_ap"] for n in NAMES]
    result = {"status": "completed", "primary": delta_order[0], "models": reports,
        "delta_order": delta_order, "point_delta_AP": [point_ap[3]-point_ap[2], point_ap[2]-point_ap[0], point_ap[3]-point_ap[1]],
        "bootstrap": {"replicates": 1000, "seed": 20261124, "unit": "canonical image group", "groups_per_draw": 2480,
            "valid": int(valid.sum()), "invalid": int((~valid).sum()),
            "ci95_linear": np.quantile(delta[valid], [.025, .975], axis=0, method="linear").T.tolist()},
        "fit_counts": {"classifiers": 2, "preprocessing": 0}, "fit_seconds": fit_seconds,
        "total_seconds": time.monotonic() - started, "other_datasets_opened": 0,
        "limitations": ["previously exposed validation: exploratory", "fixed fitted models; no training uncertainty",
            "group holdout does not establish future generalization", "one frozen forest does not exhaust nonlinear models"],
        "finished_utc": datetime.now(timezone.utc).isoformat()}
    checkpoint()
    json_new(ROOT / "results.json", result)
    print(json.dumps({"status": "completed", "classifier_fits": 2, "point_delta_AP": result["point_delta_AP"]}))


if __name__ == "__main__":
    main()
