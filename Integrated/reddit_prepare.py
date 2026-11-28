"""Reproduce the frozen Reddit v2 data preparation; no learned transformations.

Run with the existing cse258r Python (Unicode database 15.0.0).
Test exports contain inputs only. Existing different outputs are never overwritten.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
import unicodedata


HERE = Path(__file__).resolve().parent
SALT = "cse258r-a2-reddit-v1"
SOURCE_SHA = "cd98022b8efc262abefb1f155552e61f467532fc9c3606e67eda4a897536cdc2"
ASSIGNMENT_SHA = "44af29fe0585bf407439f12dd39d395d7bb0fd114b3b8fd747c60bdbc1bcc77c"
FEATURES = (
    "log_length", "digit_fraction", "punctuation_fraction", "has_question",
    "has_exclamation", "has_ellipsis", "has_bracket",
)
INPUT_FIELDS = ("post_id", "group_id", "subreddit", "year", "hour",
                "weekday", "title") + FEATURES
HEADER = ["#image_id", "unixtime", "rawtime", "title", "total_votes", "reddit_id",
          "number_of_upvotes", "subreddit", "number_of_downvotes", "localtime",
          "score", "number_of_comments", "username"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def title_key(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def title_features(title):
    compact = "".join(c for c in unicodedata.normalize("NFKC", title) if not c.isspace())
    categories = [unicodedata.category(c) for c in compact]
    denominator = max(len(compact), 1)
    values = (math.log1p(len(compact)), categories.count("Nd") / denominator,
              sum(c.startswith("P") for c in categories) / denominator,
              int("?" in compact), int("!" in compact), int("..." in compact),
              int(any(c in ("Ps", "Pe") for c in categories)))
    require(all(math.isfinite(v) for v in values), "nonfinite title feature")
    return dict(zip(FEATURES, values))


def csv_bytes(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return gzip.compress(buffer.getvalue().encode("utf-8"), compresslevel=6, mtime=0)


def prepare(source=HERE / "data_review/redditSubmissions.csv.gz", output=HERE / "prepared"):
    """Validate the frozen audit and export deterministic, stable-post-ID-order rows."""
    require(unicodedata.unidata_version == "15.0.0", "use cse258r Python with Unicode 15.0.0")
    source, output = Path(source), Path(output)
    raw = source.read_bytes()
    require(sha(raw) == SOURCE_SHA, "raw source SHA256 differs from frozen protocol")
    v1 = json.loads((HERE / "data_review/reddit_protocol_audit_20261124.json").read_text(encoding="utf-8"))
    v2 = json.loads((HERE / "data_review/reddit_main_design_audit_20261124.json").read_text(encoding="utf-8"))
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while node != parent[node]:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        left, right = find(left), find(right)
        parent[max(left, right)] = min(left, right)

    unique = {}
    invalid = []
    valid = duplicates = records = 0
    with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == HEADER, "unexpected source header")
        for record_number, values in enumerate(reader, 2):
            records += 1
            if len(values) != len(HEADER):
                invalid.append(record_number)
                continue
            row = dict(zip(HEADER, values))
            require(all(row[k].strip() for k in ("#image_id", "reddit_id", "subreddit", "title")),
                    f"blank required field at record {record_number}")
            image = int(row["#image_id"])
            for key in ("total_votes", "number_of_upvotes", "number_of_downvotes", "score", "number_of_comments"):
                int(row[key])
            for key in ("unixtime", "localtime"):
                require(math.isfinite(float(row[key])), f"invalid timestamp at {record_number}")
            require(int(row["score"]) == int(row["number_of_upvotes"]) - int(row["number_of_downvotes"]),
                    f"score inconsistency at {record_number}")
            find(image)
            valid += 1
            post = row["reddit_id"]
            if post in unique:
                previous = unique[post]
                require(all(row[k] == previous[k] for k in HEADER if k != "#image_id"),
                        f"conflicting duplicate post {post}")
                union(image, int(previous["#image_id"]))
                duplicates += 1
            else:
                unique[post] = row
    require(invalid == [53035, 67828, 67829, 67830, 67831, 67832], "malformed record set changed")
    require((records, valid, duplicates, len(unique)) == (132308, 132302, 93, 132209), "raw counts changed")
    partitions = {name: [] for name in ("train", "validation", "test")}
    assignments = []
    for post, row in sorted(unique.items()):
        group = find(int(row["#image_id"]))
        bucket = int(sha(f"{SALT}|{group}".encode("ascii")), 16) % 100
        split = "train" if bucket < 70 else "validation" if bucket < 85 else "test"
        row["group_id"] = group
        partitions[split].append(row)
        assignments.append(f"{post}\t{split}")
    assignment_sha = sha("\n".join(assignments).encode("utf-8"))
    require(assignment_sha == ASSIGNMENT_SHA, "group assignment fingerprint changed")
    require(len({find(node) for node in parent}) == 16727, "group count changed")
    require({k: len(v) for k, v in partitions.items()} == v1["split"]["all_unique_posts_counts"], "split counts changed")
    scores = defaultdict(list)
    for row in partitions["train"]:
        scores[row["subreddit"]].append(int(row["score"]))
    thresholds = []
    for community, values in sorted(scores.items()):
        values.sort()
        index, remainder = divmod(3 * (len(values) - 1), 4)
        q4 = 4 * values[index] + (remainder * (values[index + 1] - values[index]) if remainder else 0)
        positive = sum(4 * value > q4 for value in values)
        negative = len(values) - positive
        if len(values) >= 100 and positive >= 10 and negative >= 10:
            thresholds.append({"community": community, "training_posts": len(values),
                               "q75_times_four": q4, "q75": q4 / 4,
                               "training_positive": positive, "training_negative": negative,
                               "training_ties_at_q75": sum(4 * value == q4 for value in values),
                               "eligible": True, "excluded_reasons": []})
    require(thresholds == v1["eligible_community_thresholds"], "training thresholds or eligibility changed")
    q4_by_community = {r["community"]: r["q75_times_four"] for r in thresholds}
    eligible = {name: [r for r in rows if r["subreddit"] in q4_by_community] for name, rows in partitions.items()}
    train_keys = {title_key(r["title"]) for r in eligible["train"]}
    validation_keys = {title_key(r["title"]) for r in eligible["validation"]}
    previous_keys = train_keys | validation_keys
    retained = {"train": eligible["train"],
                "validation": [r for r in eligible["validation"] if title_key(r["title"]) not in train_keys],
                "test": [r for r in eligible["test"] if title_key(r["title"]) not in previous_keys]}
    summaries, exports = {}, {}
    for name, rows in retained.items():
        summary = {"v1_records": len(eligible[name]), "removed_seen_normalized_title": len(eligible[name]) - len(rows),
                   "retained_records": len(rows), "retained_groups": len({r["group_id"] for r in rows}),
                   "retained_communities": len({r["subreddit"] for r in rows})}
        if name != "test":
            labels = [int(4 * int(r["score"]) > q4_by_community[r["subreddit"]]) for r in rows]
            classes = defaultdict(set)
            for row, label in zip(rows, labels):
                classes[row["subreddit"]].add(label)
            summary.update(positive_records=sum(labels), negative_records=len(labels) - sum(labels),
                           positive_fraction=sum(labels) / len(labels),
                           two_class_communities=sum(len(values) == 2 for values in classes.values()))
        require(summary == v2["partition_summary"][name], f"v2 {name} summary changed")
        summaries[name] = summary
        output_rows = []
        for row in rows:
            dt = datetime.fromtimestamp(float(row["unixtime"]), timezone.utc)
            result = {"post_id": row["reddit_id"], "group_id": row["group_id"], "subreddit": row["subreddit"],
                      "year": dt.year, "hour": dt.hour, "weekday": dt.weekday(), "title": row["title"]}
            result.update(title_features(row["title"]))
            if name != "test":
                result.update(score=int(row["score"]), label=int(4 * int(row["score"]) > q4_by_community[row["subreddit"]]))
            output_rows.append(result)
        filename = "test_inputs.csv.gz" if name == "test" else f"{name}.csv.gz"
        exports[filename] = csv_bytes(output_rows, INPUT_FIELDS + (() if name == "test" else ("score", "label")))
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(not ({r["group_id"] for r in retained[left]} & {r["group_id"] for r in retained[right]}), "group overlap")
        require(not ({title_key(r["title"]) for r in retained[left]} & {title_key(r["title"]) for r in retained[right]}), "title overlap")
    manifest = {
        "version": "reddit-prepared-v2", "source": {"file": source.name, "bytes": len(raw), "sha256": SOURCE_SHA},
        "audit_sha256": {name: sha((HERE / "data_review" / name).read_bytes()) for name in
                         ("reddit_protocol_audit_20261124.json", "reddit_main_design_audit_20261124.json")},
        "assignment_sha256": assignment_sha, "split_salt": SALT,
        "split_rule": "SHA256 ASCII(salt|canonical_numeric_group) integer modulo100; <70 train,<85 validation,else test",
        "group_rule": "union image IDs connected by same post before dedup; canonical minimum numeric ID",
        "title_mask": v2["mask_rule"], "label_rule": v1["label_rule"], "community_rule": v1["community_rule"],
        "quality": {"csv_records": records, "invalid_record_numbers_including_header": invalid,
                    "valid_records": valid, "duplicate_post_extra_rows": duplicates, "unique_posts": len(unique),
                    "content_groups": 16727, "ineligible_posts": 4881},
        "partition_summary": summaries, "eligible_community_thresholds": thresholds,
        "training_community_counts": dict(sorted(Counter(r["subreddit"] for r in retained["train"]).items())),
        "training_utc_year_counts": dict(sorted(Counter(str(datetime.fromtimestamp(float(r["unixtime"]), timezone.utc).year) for r in retained["train"]).items())),
        "feature_spec": v1["feature_spec"], "feature_columns": list(FEATURES), "input_columns": list(INPUT_FIELDS),
        "train_validation_extra_columns": ["score", "label"], "test_has_labels_or_outcomes": False,
        "no_group_overlap": True, "no_exact_normalized_title_overlap": True,
        "environment": {"python": platform.python_version(), "executable": sys.executable,
                        "unicode_database": unicodedata.unidata_version, "dependencies": "Python standard library only"},
        "models_fitted": 0, "vectorizers_or_scalers_fitted": 0,
        "test_label_distribution_or_prediction_metrics_computed": False,
        "limitations": v2["limitations"],
        "files": {name: {"bytes": len(data), "sha256": sha(data)} for name, data in exports.items()},
    }
    exports["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    # preflight all conflicts before creating any output
    for name, data in exports.items():
        target = output / name
        require(not target.exists() or target.read_bytes() == data, f"existing output differs; preserve and review {target}")
    output.mkdir(parents=True, exist_ok=True)
    for name, data in exports.items():
        target = output / name
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(data)
        require(target.read_bytes() == data, f"output readback failed: {target}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "data_review/redditSubmissions.csv.gz")
    parser.add_argument("--output", type=Path, default=HERE / "prepared")
    args = parser.parse_args()
    manifest = prepare(args.source, args.output)
    print(json.dumps({"counts": {name: row["retained_records"] for name, row in manifest["partition_summary"].items()},
                      "models_fitted": 0, "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
