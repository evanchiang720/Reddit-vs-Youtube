import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torchvision.models import ResNet18_Weights, resnet18


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_sha(model: torch.nn.Module) -> str:
    result = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        arr = tensor.detach().cpu().contiguous().numpy()
        result.update(name.encode("utf-8"))
        result.update(str((arr.shape, arr.dtype.str)).encode("utf-8"))
        result.update(arr.tobytes())
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Extract frozen ResNet18 IMAGENET1K_V1 L2 features.")
    parser.add_argument("--cleaned", type=Path, default=Path("prepared/youtube_cleaned.csv.gz"))
    parser.add_argument("--thumbnails", type=Path, default=Path("thumbnails"))
    parser.add_argument("--output", type=Path, default=Path("features_resnet18"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    t0 = time.monotonic()
    df = pd.read_csv(args.cleaned, usecols=["video_id", "has_thumbnail"])
    df = df[df["has_thumbnail"] == True].sort_values("video_id").reset_index(drop=True)
    video_ids = df["video_id"].astype(str).tolist()
    if not video_ids:
        raise ValueError("No videos with valid thumbnails found.")

    torch.set_num_threads(args.threads)
    weights = ResNet18_Weights.IMAGENET1K_V1
    transform = weights.transforms()
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.requires_grad_(False)
    model.eval()

    before_sha = state_sha(model)
    assert not any(p.requires_grad for p in model.parameters())

    vectors = []
    total = len(video_ids)
    for start in range(0, total, args.batch_size):
        batch_ids = video_ids[start : start + args.batch_size]
        tensors = []
        for vid in batch_ids:
            img_path = args.thumbnails / f"{vid}.jpg"
            with Image.open(img_path) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                tensors.append(transform(rgb))

        batch_tensor = torch.stack(tensors)
        with torch.inference_mode():
            raw = model(batch_tensor)
            norms = torch.linalg.vector_norm(raw, dim=1, keepdim=True)
            if not (torch.isfinite(raw).all() and (norms > 0).all()):
                raise ValueError("Non-finite or zero-norm ResNet18 output detected.")
            l2 = (raw / norms).cpu().numpy().astype(np.float32, copy=False)
            vectors.append(l2)

        done = min(start + args.batch_size, total)
        if done % 640 == 0 or done == total:
            print(f"[encode] {done}/{total} elapsed={time.monotonic() - t0:.1f}s")

    features = np.concatenate(vectors, axis=0)
    assert features.shape == (total, 512)
    assert np.isfinite(features).all()
    assert np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-6)

    after_sha = state_sha(model)
    assert before_sha == after_sha

    args.output.mkdir(parents=True, exist_ok=True)
    feat_path = args.output / "features_l2.npy"
    ids_path = args.output / "video_ids.json"
    meta_path = args.output / "metadata.json"

    np.save(feat_path, features, allow_pickle=False)
    ids_path.write_text(json.dumps(video_ids, indent=2) + "\n", encoding="utf-8")

    metadata = {
        "model": "resnet18",
        "weights": "ResNet18_Weights.IMAGENET1K_V1",
        "transform": str(transform),
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "encoder_state_before": before_sha,
        "encoder_state_after": after_sha,
        "encoder_finetunes": 0,
        "features_sha256": sha256_file(feat_path),
        "video_ids_sha256": sha256_file(ids_path),
        "torch_version": torch.__version__,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()