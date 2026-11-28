"""Encode one frozen image representation, then separately fit the four planned heads."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import unicodedata
import warnings

import joblib
import numpy as np
from PIL import Image, ImageOps
import scipy
from scipy import sparse
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from reddit_round1 import LR_PARAMS, TEXT_PARAMS, categorical, cyclic, normalized_title


HERE = Path(__file__).resolve().parent
MODELS = ("B", "BT", "BI", "BTI")
LIMIT_SECONDS = 1800


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest(path):
    return sha_bytes(Path(path).read_bytes())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def save_array(path, value):
    with Path(path).open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def event(path, name, **details):
    value = dict(utc=datetime.now(timezone.utc).isoformat(), event=name, **details)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def install_guards():
    def guard(name, arguments):
        if name == "socket.connect":
            raise PermissionError("network access is outside this experiment")
        if name == "open" and arguments and isinstance(arguments[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(arguments[0]))
            if path.name.casefold() in {"test_inputs.csv.gz", "redditsubmissions.csv.gz"} or any(
                    part.casefold() == "final_test" for part in path.parts):
                raise PermissionError("test and original raw archive access are outside this experiment")
    sys.addaudithook(guard)


def load_inputs(path):
    manifest = read_json(path)
    plan_path = Path(manifest["plan_path"])
    assert digest(plan_path) == manifest["plan_sha256"]
    plan = read_json(plan_path)
    assert plan["models"] == list(MODELS) and plan["lr"] == LR_PARAMS
    assert plan["budgets"]["classifier_fits"] == 4 and plan["budgets"]["encoder_finetuning"] == 0
    assert plan["budgets"]["cpu_soft_limit_seconds"] == LIMIT_SECONDS
    asset_path = Path(manifest["assets"]["path"])
    assert digest(asset_path) == manifest["assets"]["sha256"]
    assets = read_json(asset_path)["items"]
    assets = sorted(assets, key=lambda row: int(row["asset_id"]))
    assert len({r["asset_id"] for r in assets}) == len(assets)
    assert all(r["asset_id"] == r["group_id"] for r in assets)
    assert len({r["preprocess_sha256"] for r in assets}) == len(assets)
    by_group = {r["group_id"]: r for r in assets}
    rows, labels = {}, {}
    for split in ("train", "validation"):
        config = manifest["partitions"][split]
        assert digest(config["path"]) == config["sha256"]
        assert digest(config["original_path"]) == config["original_sha256"]
        with gzip.open(config["path"], "rt", encoding="utf-8", newline="") as stream:
            rows[split] = list(csv.DictReader(stream))
        assert len(rows[split]) == config["records"]
        assert len({r["group_id"] for r in rows[split]}) == config["groups"]
        assert len({r["post_id"] for r in rows[split]}) == len(rows[split])
        assert all(r["subreddit"] in {"funny", "pics"} and by_group[r["group_id"]]["split"] == split
                   for r in rows[split])
        labels[split] = np.asarray([int(r["label"]) for r in rows[split]], dtype=np.int64)
        assert set(labels[split]) == {0, 1}
    for key in ("post_id", "group_id"):
        assert not {r[key] for r in rows["train"]} & {r[key] for r in rows["validation"]}
    assert set(by_group) == {r["group_id"] for part in rows.values() for r in part}
    assert not {normalized_title(r["title"]) for r in rows["train"]} & {
        normalized_title(r["title"]) for r in rows["validation"]}
    return manifest, assets, rows, labels


def environment():
    return dict(python=platform.python_version(), executable=sys.executable,
                unicode_database=unicodedata.unidata_version, numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, joblib=joblib.__version__,
                helper_source_sha256=digest(HERE / "reddit_round1.py"), cpu_threads=2)


def state_sha(model):
    result = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        result.update(name.encode())
        result.update(str((array.shape, array.dtype.str)).encode())
        result.update(array.tobytes())
    return result.hexdigest()


def encode(data_path, output):
    began, cpu_began = time.monotonic(), time.process_time()
    manifest, assets, _, _ = load_inputs(data_path)
    assert manifest["weights_path"] and manifest["weights_sha256"]
    weights_path = Path(manifest["weights_path"])
    assert digest(weights_path) == manifest["weights_sha256"]
    directory = output / "encode"
    directory.mkdir(parents=False, exist_ok=False)
    import torch
    import torchvision
    from torchvision.models import ResNet18_Weights, resnet18
    assert torch.__version__ == "2.9.1+cpu" and torchvision.__version__ == "0.24.1+cpu"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = resnet18(weights=None)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    del checkpoint
    model.fc = torch.nn.Identity()
    model.requires_grad_(False)
    model.eval()
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    before = state_sha(model)
    assert not any(p.requires_grad for p in model.parameters())
    vectors, preprocessing = [], []
    log = directory / "events.jsonl"
    for start in range(0, len(assets), 32):
        assert time.monotonic()-began <= LIMIT_SECONDS and time.process_time()-cpu_began <= LIMIT_SECONDS
        batch = []
        for asset in assets[start:start+32]:
            path = Path(asset["path"])
            assert path.stat().st_size == asset["bytes"] and digest(path) == asset["file_sha256"]
            with Image.open(path) as image:
                frames = getattr(image, "n_frames", 1)
                frame = (frames-1)//2
                assert frames == asset["frames"] and frame == asset["frame_index"]
                image.seek(frame)
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                rgb_sha = sha_bytes(f"{rgb.width}x{rgb.height}|".encode()+rgb.tobytes())
                assert rgb_sha == asset["selected_rgb_sha256"]
                tensor = transform(rgb)
            tensor_sha = sha_bytes(tensor.cpu().numpy().tobytes())
            assert tuple(tensor.shape) == (3, 224, 224) and tensor_sha == asset["preprocess_sha256"]
            preprocessing.append(dict(asset_id=asset["asset_id"], frame_index=frame,
                                      selected_rgb_sha256=rgb_sha, preprocess_sha256=tensor_sha))
            batch.append(tensor)
        with torch.inference_mode():
            raw = model(torch.stack(batch))
            norms = torch.linalg.vector_norm(raw, dim=1, keepdim=True)
            assert raw.shape == (len(batch), 512) and torch.isfinite(raw).all() and (norms > 0).all()
            vectors.append((raw/norms).cpu().numpy().astype(np.float32, copy=False))
        event(log, "encoded_batch", completed=min(start+32, len(assets)), model_state_updated=False)
    features = np.concatenate(vectors, axis=0)
    assert np.isfinite(features).all() and np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)
    after = state_sha(model)
    assert after == before and not model.training and not any(p.requires_grad for p in model.parameters())
    assert digest(weights_path) == manifest["weights_sha256"]
    save_array(directory / "features_l2.npy", features)
    write_json(directory / "asset_ids.json", [r["asset_id"] for r in assets])
    write_json(directory / "preprocessing.json", preprocessing)
    metadata = dict(data_manifest_sha256=digest(data_path), plan_sha256=manifest["plan_sha256"],
        assets_sha256=manifest["assets"]["sha256"], weights_path=str(weights_path),
        weights_sha256=manifest["weights_sha256"], features_sha256=digest(directory / "features_l2.npy"),
        asset_ids_sha256=digest(directory / "asset_ids.json"), shape=list(features.shape), dtype=str(features.dtype),
        encoder_state_before=before, encoder_state_after=after, encoder_finetunes=0,
        encoder_training_mode=False, trainable_encoder_parameters=0, batch_size=32,
        transform=str(transform), frames="floor((n_frames-1)/2), including static0",
        torch=torch.__version__, torchvision=torchvision.__version__, environment=environment(),
        wall_seconds=time.monotonic()-began, cpu_seconds=time.process_time()-cpu_began)
    write_json(directory / "metadata.json", metadata)
    print(json.dumps(dict(stage="encode", assets=len(assets), dimensions=512,
                         wall_seconds=metadata["wall_seconds"], cpu_seconds=metadata["cpu_seconds"],
                         encoder_state_unchanged=True, classifier_fits=0), indent=2))


def measures(rows, labels, scores):
    assert scores.shape == labels.shape and np.isfinite(scores).all()
    result = dict(ap=float(average_precision_score(labels, scores)),
                  roc_auc=float(roc_auc_score(labels, scores)), posts=len(rows), positives=int(labels.sum()))
    result["by_community"] = {}
    for community in ("funny", "pics"):
        index = np.asarray([r["subreddit"] == community for r in rows])
        y, score = labels[index], scores[index]
        two_class = len(np.unique(y)) == 2
        result["by_community"][community] = dict(posts=int(index.sum()), positives=int(y.sum()),
            ap=float(average_precision_score(y, score)) if two_class else None,
            roc_auc=float(roc_auc_score(y, score)) if two_class else None)
    return result


def bootstrap(directory, rows, labels, scores, budget):
    groups = sorted({r["group_id"] for r in rows}, key=int)
    indices = [np.asarray([i for i, r in enumerate(rows) if r["group_id"] == g], dtype=np.int64) for g in groups]
    draws = np.random.default_rng(20261124).integers(0, len(groups), size=(1000, len(groups)), dtype=np.int32)
    save_array(directory / "bootstrap_draws.npy", draws)
    write_json(directory / "bootstrap_group_order.json", groups)
    all_ap = np.full((1000, 4), np.nan)
    for number, draw in enumerate(draws):
        budget()
        index = np.concatenate([indices[int(i)] for i in draw])
        y = labels[index]
        if len(np.unique(y)) != 2:
            continue
        all_ap[number] = [average_precision_score(y, scores[name][index]) for name in MODELS]
    deltas = np.column_stack((all_ap[:, 2]-all_ap[:, 0], all_ap[:, 3]-all_ap[:, 2]))
    valid = np.isfinite(deltas).all(axis=1)
    assert valid.any()
    save_array(directory / "bootstrap_ap.npy", all_ap)
    save_array(directory / "bootstrap_deltas.npy", deltas)
    save_array(directory / "bootstrap_valid.npy", valid)
    comparisons = {}
    for column, (name, newer, older) in enumerate((("BI_minus_B", "BI", "B"), ("BTI_minus_BI", "BTI", "BI"))):
        comparisons[name] = dict(point=float(average_precision_score(labels, scores[newer])-
            average_precision_score(labels, scores[older])), interval95=np.percentile(deltas[valid, column], [2.5, 97.5]).tolist())
    result = dict(unit="canonical image group; include every sampled group's posts", seed=20261124,
        planned_draws=1000, valid_draws=int(valid.sum()), invalid_draws=int((~valid).sum()),
        no_redraw=True, model_order=list(MODELS), comparisons=comparisons,
        interpretation="descriptive exploratory intervals conditional on fixed fitted models; no causal or equivalence claim")
    write_json(directory / "bootstrap.json", result)
    return result


def fit(data_path, output):
    began, cpu_began = time.monotonic(), time.process_time()
    manifest, _, rows, labels = load_inputs(data_path)
    assert manifest["allow_fit"] is True, "frozen manifest has not enabled the fit stage"
    encoded = output / "encode"
    metadata = read_json(encoded / "metadata.json")
    assert metadata["data_manifest_sha256"] == digest(data_path)
    assert metadata["plan_sha256"] == manifest["plan_sha256"]
    assert metadata["weights_sha256"] == manifest["weights_sha256"] == digest(manifest["weights_path"])
    assert metadata["features_sha256"] == digest(encoded / "features_l2.npy")
    assert metadata["asset_ids_sha256"] == digest(encoded / "asset_ids.json")
    assert metadata["environment"]["helper_source_sha256"] == environment()["helper_source_sha256"]
    assert metadata["encoder_state_before"] == metadata["encoder_state_after"]
    features = np.load(encoded / "features_l2.npy", allow_pickle=False)
    ids = read_json(encoded / "asset_ids.json")
    assert features.shape == (len(ids), 512) and np.isfinite(features).all()
    assert np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-6)
    position = {g: i for i, g in enumerate(ids)}
    directory = output / "fit"
    directory.mkdir(parents=False, exist_ok=False)
    ledger = directory / "fit_ledger.jsonl"

    def budget():
        assert metadata["wall_seconds"]+time.monotonic()-began <= LIMIT_SECONDS, "wall budget reached; stop"
        assert metadata["cpu_seconds"]+time.process_time()-cpu_began <= LIMIT_SECONDS, "CPU budget reached; stop"

    budget()
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
    encoder.fit(categorical(rows["train"]))
    vectorizer = TfidfVectorizer(**TEXT_PARAMS, dtype=np.float64)
    vectorizer.fit([normalized_title(r["title"]) for r in rows["train"]])
    blocks, matrices = {}, {}
    for split in ("train", "validation"):
        context = sparse.hstack((encoder.transform(categorical(rows[split])), cyclic(rows[split])), format="csr")
        text = vectorizer.transform([normalized_title(r["title"]) for r in rows[split]])
        image = sparse.csr_matrix(features[[position[r["group_id"]] for r in rows[split]]], dtype=np.float64)
        blocks[split] = dict(B=context, T=text, I=image)
        matrices[split] = {"B": context, "BT": sparse.hstack((context, text), format="csr"),
            "BI": sparse.hstack((context, image), format="csr"),
            "BTI": sparse.hstack((context, text, image), format="csr")}
        for name, value in blocks[split].items():
            assert np.isfinite(value.data).all()
            sparse.save_npz(directory / f"{split}_{name}.npz", value)
        save_array(directory / f"{split}_labels.npy", labels[split])
        write_json(directory / f"{split}_post_ids.json", [r["post_id"] for r in rows[split]])
    joblib.dump(encoder, directory / "context_encoder.joblib")
    joblib.dump(vectorizer, directory / "title_vectorizer.joblib")
    scores = {split: {} for split in rows}
    results = {}
    for number, name in enumerate(MODELS, start=1):
        budget()
        model = LogisticRegression(**LR_PARAMS)
        fit_began = time.monotonic()
        event(ledger, "fit_started", number=number, model=name, params=LR_PARAMS,
              data_manifest_sha256=digest(data_path), shape=list(matrices["train"][name].shape))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with threadpool_limits(limits=2):
                    model.fit(matrices["train"][name], labels["train"])
            except Exception as error:
                event(ledger, "fit_failed", number=number, model=name, error=type(error).__name__, detail=str(error))
                raise
        warning_rows = [dict(category=w.category.__name__, message=str(w.message)) for w in caught]
        joblib.dump(model, directory / f"{name}.joblib")
        event(ledger, "fit_finished", number=number, model=name, params=LR_PARAMS,
              seconds=time.monotonic()-fit_began, n_iter=model.n_iter_.tolist(), warnings=warning_rows)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise RuntimeError(f"{name} convergence warning; stop without retry or further fits")
        budget()
        results[name] = {}
        for split in ("train", "validation"):
            prediction = model.decision_function(matrices[split][name])
            scores[split][name] = prediction
            save_array(directory / f"{split}_{name}_scores.npy", prediction)
            results[name][split] = measures(rows[split], labels[split], prediction)
        write_json(directory / f"{name}_metrics.json", results[name])
    for split in rows:
        with gzip.open(directory / f"{split}_predictions.csv.gz", "xt", encoding="utf-8", newline="") as stream:
            fields = ["post_id", "group_id", "subreddit", "label"]+[name+"_score" for name in MODELS]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index, row in enumerate(rows[split]):
                record = {key: row[key] for key in fields[:4]}
                record.update({name+"_score": float(scores[split][name][index]) for name in MODELS})
                writer.writerow(record)
    intervals = bootstrap(directory, rows["validation"], labels["validation"], scores["validation"], budget)
    result = dict(data_manifest_sha256=digest(data_path), plan_sha256=manifest["plan_sha256"],
        feature_sha256=metadata["features_sha256"], classifier_fits=4, encoder_finetunes=0,
        models=results, bootstrap=intervals, lr_params=LR_PARAMS,
        tfidf_params={**TEXT_PARAMS, "dtype": "float64"}, environment=environment(),
        block_shapes={split: {name: list(value.shape) for name, value in part.items()} for split, part in blocks.items()},
        wall_seconds=time.monotonic()-began, cpu_seconds=time.process_time()-cpu_began,
        cumulative_wall_seconds=metadata["wall_seconds"]+time.monotonic()-began,
        cumulative_cpu_seconds=metadata["cpu_seconds"]+time.process_time()-cpu_began,
        no_test_access=True, no_model_or_parameter_search=True)
    write_json(directory / "summary.json", result)
    print(json.dumps(dict(stage="fit", classifier_fits=4,
        validation_ap={name: results[name]["validation"]["ap"] for name in MODELS},
        comparisons=intervals["comparisons"], wall_seconds=result["wall_seconds"]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("encode", "fit"), required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    install_guards()
    assert unicodedata.unidata_version == "15.0.0" and sklearn.__version__ == "1.9.1"
    assert args.output.is_dir(), "use the existing experiment directory"
    if args.stage == "encode":
        encode(args.data_manifest, args.output)
    else:
        fit(args.data_manifest, args.output)


if __name__ == "__main__":
    main()
