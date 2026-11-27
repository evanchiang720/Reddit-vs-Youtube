import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import threading
import time

import pandas as pd
from PIL import Image
import requests

THREAD_LOCAL = threading.local()


def get_session() -> requests.Session:
    if not hasattr(THREAD_LOCAL, "session"):
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0"})
        THREAD_LOCAL.session = session
    return THREAD_LOCAL.session


def is_valid_image_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def is_valid_image_bytes(data: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        return True
    except Exception:
        return False


def fetch_one(video_id: str, out_dir: Path, timeout: float, retries: int) -> str:
    save_path = out_dir / f"{video_id}.jpg"
    if is_valid_image_file(save_path):
        return "already_valid"

    session = get_session()
    for res in ("hqdefault", "mqdefault"):
        url = f"https://i.ytimg.com/vi/{video_id}/{res}.jpg"
        for attempt in range(retries):
            try:
                resp = session.get(url, timeout=timeout)
                if resp.status_code == 200 and is_valid_image_bytes(resp.content):
                    save_path.write_bytes(resp.content)
                    return f"downloaded_{res}"
                if resp.status_code == 404:
                    break
            except requests.RequestException:
                time.sleep(0.3 * (attempt + 1))
    return "failed"


def main():
    parser = argparse.ArgumentParser(description="Download missing YouTube thumbnails.")
    parser.add_argument("--cleaned", type=Path, default=Path("prepared/youtube_cleaned.csv.gz"))
    parser.add_argument("--thumbnails", type=Path, default=Path("thumbnails"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    df = pd.read_csv(args.cleaned, usecols=["video_id"])
    video_ids = df["video_id"].astype(str).unique().tolist()
    args.thumbnails.mkdir(parents=True, exist_ok=True)

    counts = {"already_valid": 0, "downloaded_hqdefault": 0, "downloaded_mqdefault": 0, "failed": 0}
    failed_ids = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(fetch_one, vid, args.thumbnails, args.timeout, args.retries): vid
            for vid in video_ids
        }
        for idx, future in enumerate(as_completed(futures), start=1):
            vid = futures[future]
            status = future.result()
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                failed_ids.append(vid)
            if idx % 500 == 0 or idx == len(video_ids):
                print(f"[progress] {idx}/{len(video_ids)} | {counts}")

    report = {
        "total_videos": len(video_ids),
        "counts": counts,
        "failed_sample": failed_ids[:20],
    }
    Path("prepared/thumbnail_download_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()