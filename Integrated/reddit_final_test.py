"""Evaluate frozen R0/R1 once and run the predeclared paired group bootstrap."""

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

import joblib
import numpy as np
from scipy import sparse
import sklearn
from sklearn.metrics import average_precision_score

from reddit_round1 import categorical, cyclic, normalized_title, metrics, require, write_json


HERE = Path(__file__).resolve().parent
SEED = 20261124
REPLICATES = 1000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forbidden_fit(*args, **kwargs):
    raise RuntimeError("final evaluation cannot fit any component")


def run():
    require(unicodedata.unidata_version == "15.0.0" and sklearn.__version__ == "1.9.1",
            "use the frozen course environment")
    output = HERE / "final_test"
    require(not output.exists(), "final test already started; no automatic repeat evaluation")
    started = time.monotonic()
    original = HERE / "round1"
    frozen = json.loads((HERE / "r2/freeze_R0_R1.json").read_text(encoding="utf-8"))
    for name, digest in frozen["artifact_sha256"].items():
        require(sha(original / name) == digest, f"frozen artifact changed: {name}")
    manifest_path = HERE / "prepared/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_results = json.loads((original / "results.json").read_text(encoding="utf-8"))
    require(sha(manifest_path) == original_results["data_sha256"]["manifest.json"], "data manifest changed")
    input_path = HERE / "prepared/test_inputs.csv.gz"
    raw_path = HERE / "data_review/redditSubmissions.csv.gz"
    require(sha(input_path) == manifest["files"][input_path.name]["sha256"], "test inputs changed")
    require(sha(raw_path) == manifest["source"]["sha256"], "archive changed")
    sources = {"runner": Path(__file__).resolve(), "helpers": HERE / "reddit_round1.py",
               "manifest": manifest_path, "test_inputs": input_path, "raw_for_target_join": raw_path}
    hashes = {name: sha(path) for name, path in sources.items()}
    require(hashes["helpers"] == frozen["input_sha256"]["round1_helpers"], "helper source changed")
    output.mkdir()
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                purpose="one final R0/R1 evaluation, no refitting or selection based on test",
                input_sha256=hashes, frozen_artifact_sha256=frozen["artifact_sha256"],
                test_population="frozen v2 input manifest, exactly 17710 posts / 2523 image-ID union groups",
                target="join original score by post_id only; label=4*score>existing training community q4; no new thresholds",
                bootstrap=dict(unit="canonical image-ID union group", group_order="ascending numeric canonical group ID",
                               replicates=REPLICATES, rng="numpy.Generator(numpy.PCG64(20261124))",
                               draws="G group indices with replacement per replicate; every drawn group contributes all rows",
                               pairing="identical row indices for R0 and R1", refits=0,
                               invalid="single-class replicate is recorded invalid, never redrawn",
                               interval="valid delta AP 2.5/97.5 percentiles, NumPy linear interpolation"),
                stop="accept outcome; do not tune, change splits, add model or run YouTube",
                classifier_fits=0, preprocessing_fits=0,
                environment=dict(python=sys.version.split()[0], numpy=np.__version__, sklearn=sklearn.__version__,
                                 unicode_database=unicodedata.unidata_version, executable=sys.executable))
    write_json(output / "plan.json", plan)

    def event(stage, **details):
        value = dict(stage=stage, wall_seconds=time.monotonic()-started, **details)
        with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value) + "\n")
        print(json.dumps(value), flush=True)

    event("frozen_hashes_validated_plan_saved")
    with gzip.open(input_path, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 17710 and len({r["group_id"] for r in rows}) == 2523, "test structure differs")
    post_ids = [r["post_id"] for r in rows]
    require(post_ids == sorted(post_ids) and len(set(post_ids)) == len(rows), "test IDs/order differ")
    require(not {"score", "label"} & set(rows[0]), "test input export unexpectedly has outcomes")
    wanted = set(post_ids)
    scores = {}
    raw_metadata = {}
    with gzip.open(raw_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        require(len(header) == 13 and "reddit_id" in header and "score" in header, "archive header differs")
        for values in reader:
            if len(values) != len(header):
                continue
            row = dict(zip(header, values))
            post = row["reddit_id"]
            if post not in wanted:
                continue
            value = int(row["score"])
            require(value == int(row["number_of_upvotes"])-int(row["number_of_downvotes"]), "target inconsistency")
            require(post not in scores or scores[post] == value, "duplicate target disagreement")
            scores[post] = value
            raw_metadata[post] = (row["title"], row["subreddit"], float(row["unixtime"]))
    require(set(scores) == wanted, "test target join incomplete")
    q4 = {r["community"]: r["q75_times_four"] for r in manifest["eligible_community_thresholds"]}
    for row in rows:
        title, community, timestamp = raw_metadata[row["post_id"]]
        dt = datetime.fromtimestamp(timestamp, timezone.utc)
        require((title, community, str(dt.year), str(dt.hour), str(dt.weekday())) ==
                (row["title"], row["subreddit"], row["year"], row["hour"], row["weekday"]), "test input/target ID metadata mismatch")
    labels = np.asarray([int(4*scores[r["post_id"]] > q4[r["subreddit"]]) for r in rows], dtype=np.int64)
    require(len(np.unique(labels)) == 2, "test task not evaluable; stop without resplitting")
    preprocessing = joblib.load(original / "preprocessing.joblib")
    encoder, vectorizer = preprocessing["encoder"], preprocessing["vectorizer"]
    for component in (encoder, vectorizer):
        component.fit = forbidden_fit
        component.fit_transform = forbidden_fit
    context = sparse.hstack((encoder.transform(categorical(rows)), cyclic(rows)), format="csr")
    text = vectorizer.transform([normalized_title(r["title"]) for r in rows])
    matrices = {"R0": context, "R1": sparse.hstack((context, text), format="csr")}
    predictions, reports = {}, {}
    for name in ("R0", "R1"):
        model = joblib.load(original / f"{name}_model.joblib")
        model.fit = forbidden_fit
        predictions[name] = model.decision_function(matrices[name])
        reports[name] = metrics(rows, labels, predictions[name])
    event("frozen_model_predictions_complete", posts=len(rows), groups=2523)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("post_id", "group_id", "community", "score", "label", "R0_score", "R1_score"))
    writer.writerows((r["post_id"], r["group_id"], r["subreddit"], scores[r["post_id"]], int(labels[i]),
                      float(predictions["R0"][i]), float(predictions["R1"][i])) for i, r in enumerate(rows))
    with (output / "test_predictions.csv.gz").open("xb") as stream:
        stream.write(gzip.compress(buffer.getvalue().encode("utf-8"), mtime=0))
    groups = sorted({r["group_id"] for r in rows}, key=int)
    group_index = {group: i for i, group in enumerate(groups)}
    row_group = np.asarray([group_index[r["group_id"]] for r in rows])
    group_rows = [np.flatnonzero(row_group == i) for i in range(len(groups))]
    rng = np.random.Generator(np.random.PCG64(SEED))
    replicates = []
    for number in range(REPLICATES):
        draws = rng.integers(0, len(groups), size=len(groups))
        indices = np.concatenate([group_rows[i] for i in draws])
        truth = labels[indices]
        valid = len(np.unique(truth)) == 2
        ap0 = float(average_precision_score(truth, predictions["R0"][indices])) if valid else None
        ap1 = float(average_precision_score(truth, predictions["R1"][indices])) if valid else None
        replicates.append(dict(replicate=number, valid=valid, posts=len(indices), positives=int(truth.sum()),
                               group_draw_sha256=hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest(),
                               R0_ap=ap0, R1_ap=ap1, delta_ap=ap1-ap0 if valid else None))
        if (number+1) % 250 == 0:
            event("bootstrap_progress", completed=number+1)
    valid_deltas = [r["delta_ap"] for r in replicates if r["valid"]]
    interval = np.percentile(valid_deltas, [2.5, 97.5], method="linear").tolist() if valid_deltas else None
    write_json(output / "bootstrap_replicates.json", replicates)
    for name, digest in frozen["artifact_sha256"].items():
        require(sha(original / name) == digest, f"frozen artifact changed during evaluation: {name}")
    require(all(sha(path) == hashes[name] for name, path in sources.items()), "evaluation input/source changed")
    results = dict(models=reports, constant_reference=dict(ap=float(labels.mean()), roc_auc=0.5),
                   delta_ap=reports["R1"]["pooled_ap"]-reports["R0"]["pooled_ap"],
                   paired_group_bootstrap=dict(replicates=REPLICATES, valid=len(valid_deltas),
                                               invalid=REPLICATES-len(valid_deltas), seed=SEED,
                                               groups=len(groups), interval_95_percentile=interval),
                   target_join_posts=len(scores), input_sha256=hashes,
                   frozen_artifact_sha256=frozen["artifact_sha256"], environment=plan["environment"],
                   classifier_fits=0, preprocessing_fits=0, youtube_accessed=False,
                   limitations=["fixed-model group-resampling uncertainty, not training-set or causal uncertainty",
                                "held-out historical archive, not future-time or unseen-community evaluation",
                                "test is now exposed; no subsequent tuning using this result"],
                   wall_seconds=time.monotonic()-started)
    write_json(output / "results.json", results)
    event("final_results_saved_stop", delta_ap=results["delta_ap"], interval=interval,
          valid_replicates=len(valid_deltas), classifier_fits=0)


if __name__ == "__main__":
    run()
