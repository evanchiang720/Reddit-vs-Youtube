import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from PIL import Image

SALT = "cse258r-a2-youtube-v1"

HEADER_ALIAS = {
    "\u89c0\u770b\u6b21\u6578": "views",
}

RAW_INPUT_FIELDS = [
    "video_id",
    "title",
    "publish_time_raw",
    "duration_seconds",
]

FORM_FEATURES = [
    "log_length",
    "digit_fraction",
    "punctuation_fraction",
    "has_question",
    "has_exclamation",
    "has_ellipsis",
    "has_bracket",
]

INPUT_FIELDS = [
    "video_id",
    "publish_date",
    "year",
    "weekday",
    "duration_seconds",
    "title",
    "has_thumbnail",
    "thumb_width",
    "thumb_height",
] + FORM_FEATURES

OUTCOME_FIELDS = [
    "views",
    "engaged_views",
    "watch_time_hours",
    "avg_percentage_viewed",
    "impressions",
    "impressions_ctr_pct",
    "subscribers_gained",
    "subscribers_net",
    "likes",
    "dislikes",
    "comments",
]

FORMULA_ERRORS = {"#NAME?", "#VALUE!", "#REF!", "#DIV/0!", "#N/A", "#NUM!", "#ERROR!"}

MONTH_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_title(title: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(title)).casefold().split())


def extract_title_features(title: str) -> dict:
    compact = "".join(c for c in unicodedata.normalize("NFKC", str(title)) if not c.isspace())
    categories = [unicodedata.category(c) for c in compact]
    denom = max(len(compact), 1)
    return {
        "log_length": math.log1p(len(compact)),
        "digit_fraction": categories.count("Nd") / denom,
        "punctuation_fraction": sum(c.startswith("P") for c in categories) / denom,
        "has_question": int("?" in compact),
        "has_exclamation": int("!" in compact),
        "has_ellipsis": int("..." in compact),
        "has_bracket": int(any(c in ("Ps", "Pe") for c in categories)),
    }


def parse_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .replace({"": np.nan, "--": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_single_date(value: object) -> pd.Timestamp:
    text = str(value).strip()

    m_dmy = re.fullmatch(r"(\d{1,2})-([A-Za-z]{3})-(\d{2,4})", text)
    if m_dmy:
        day = int(m_dmy.group(1))
        month = MONTH_MAP.get(m_dmy.group(2).lower())
        year = int(m_dmy.group(3))
        if year < 100:
            year += 2000 if year < 70 else 1900
        if month is not None:
            try:
                return pd.Timestamp(year=year, month=month, day=day)
            except ValueError:
                return pd.NaT

    m_mdy = re.fullmatch(r"([A-Za-z]{3})\s+(\d{1,2}),\s*(\d{4})", text)
    if m_mdy:
        month = MONTH_MAP.get(m_mdy.group(1).lower())
        day = int(m_mdy.group(2))
        year = int(m_mdy.group(3))
        if month is not None:
            try:
                return pd.Timestamp(year=year, month=month, day=day)
            except ValueError:
                return pd.NaT

    m_iso = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m_iso:
        try:
            return pd.Timestamp(
                year=int(m_iso.group(1)),
                month=int(m_iso.group(2)),
                day=int(m_iso.group(3)),
            )
        except ValueError:
            return pd.NaT

    return pd.to_datetime(text, errors="coerce")


def inspect_thumbnail(thumb_dir: Path, video_id: str) -> tuple[bool, int, int]:
    path = thumb_dir / f"{video_id}.jpg"
    if not path.is_file():
        return False, 0, 0
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
        return True, int(w), int(h)
    except Exception:
        return False, 0, 0


def assign_split(video_id: str) -> str:
    bucket = int(hashlib.sha256(f"{SALT}|{video_id}".encode("ascii")).hexdigest(), 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def main():
    parser = argparse.ArgumentParser(description="Prepare and split YouTube Studio export.")
    parser.add_argument("--source", type=Path, default=Path("data/youtube_studio_raw.csv"))
    parser.add_argument("--thumbnails", type=Path, default=Path("thumbnails"))
    parser.add_argument("--output", type=Path, default=Path("prepared"))
    args = parser.parse_args()

    if not args.source.is_file():
        raise FileNotFoundError(f"Missing source file: {args.source}")

    df = pd.read_csv(args.source, encoding="utf-8-sig")
    df = df.rename(columns={str(c).strip(): HEADER_ALIAS.get(str(c).strip(), str(c).strip()) for c in df.columns})

    required = set(RAW_INPUT_FIELDS + OUTCOME_FIELDS)
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    raw_rows = len(df)
    print(f"[stage] raw_rows={raw_rows}")

    df["video_id"] = df["video_id"].astype(str).str.strip()
    valid_id_mask = df["video_id"].str.match(r"^[A-Za-z0-9_-]{11}$", na=False)
    invalid_id_rows = int((~valid_id_mask).sum())
    df = df.loc[valid_id_mask].copy()
    print(f"[stage] after_valid_id={len(df)} (removed={invalid_id_rows})")
    if df.empty:
        raise ValueError("No rows left after video_id validation.")

    df["title"] = df["title"].astype(str)
    bad_title_mask = df["title"].str.strip().isin(FORMULA_ERRORS) | (df["title"].str.strip() == "")
    invalid_title_rows = int(bad_title_mask.sum())
    df = df.loc[~bad_title_mask].copy()
    print(f"[stage] after_valid_title={len(df)} (removed={invalid_title_rows})")
    if df.empty:
        raise ValueError("No rows left after title validation.")

    dt = pd.Series([parse_single_date(v) for v in df["publish_time_raw"]], index=df.index)
    bad_date_rows = int(dt.isna().sum())
    if bad_date_rows > 0:
        bad_samples = df.loc[dt.isna(), "publish_time_raw"].head(5).tolist()
        print(f"[warn] unparsed date samples: {bad_samples}")
    df = df.loc[dt.notna()].copy()
    dt = dt.loc[df.index]
    print(f"[stage] after_valid_date={len(df)} (removed={bad_date_rows})")
    if df.empty:
        raise ValueError("No rows left after date parsing.")

    df["publish_date"] = dt.dt.strftime("%Y-%m-%d")
    df["year"] = dt.dt.year.astype(int)
    df["weekday"] = dt.dt.weekday.astype(int)

    numeric_cols = ["duration_seconds"] + OUTCOME_FIELDS
    for col in numeric_cols:
        df[col] = parse_numeric(df[col])

    before_dedup = len(df)
    df = df.sort_values("video_id").drop_duplicates(subset=["video_id"], keep="first").reset_index(drop=True)
    duplicate_rows = before_dedup - len(df)
    print(f"[stage] after_dedup={len(df)} (removed={duplicate_rows})")

    thumb_info = [inspect_thumbnail(args.thumbnails, vid) for vid in df["video_id"]]
    df["has_thumbnail"] = [x[0] for x in thumb_info]
    df["thumb_width"] = [x[1] for x in thumb_info]
    df["thumb_height"] = [x[2] for x in thumb_info]

    feat_df = pd.DataFrame([extract_title_features(t) for t in df["title"]], columns=FORM_FEATURES)
    for col in FORM_FEATURES:
        df[col] = feat_df[col].values

    df["title_key"] = [normalize_title(t) for t in df["title"]]
    df["split"] = [assign_split(vid) for vid in df["video_id"]]

    train_raw = df[df["split"] == "train"].copy()
    val_raw = df[df["split"] == "validation"].copy()
    test_raw = df[df["split"] == "test"].copy()

    train_keys = set(train_raw["title_key"])
    val_keys_all = set(val_raw["title_key"])
    prev_keys = train_keys | val_keys_all

    train_ret = train_raw.copy()
    val_ret = val_raw[~val_raw["title_key"].isin(train_keys)].copy()
    test_ret = test_raw[~test_raw["title_key"].isin(prev_keys)].copy()

    args.output.mkdir(parents=True, exist_ok=True)

    full_path = args.output / "youtube_cleaned.csv.gz"
    df.to_csv(full_path, index=False, compression="gzip", encoding="utf-8")

    train_cols = INPUT_FIELDS + OUTCOME_FIELDS
    train_ret[train_cols].to_csv(args.output / "train.csv.gz", index=False, compression="gzip", encoding="utf-8")
    val_ret[train_cols].to_csv(args.output / "validation.csv.gz", index=False, compression="gzip", encoding="utf-8")
    test_ret[INPUT_FIELDS].to_csv(args.output / "test_inputs.csv.gz", index=False, compression="gzip", encoding="utf-8")

    manifest = {
        "source_file": str(args.source),
        "source_sha256": sha256_file(args.source),
        "salt": SALT,
        "cleaning_summary": {
            "raw_rows": raw_rows,
            "invalid_id_rows_removed": invalid_id_rows,
            "invalid_title_rows_removed": invalid_title_rows,
            "invalid_date_rows_removed": bad_date_rows,
            "duplicate_rows_removed": duplicate_rows,
            "cleaned_unique_videos": len(df),
            "valid_thumbnails": int(df["has_thumbnail"].sum()),
            "missing_thumbnails": int((~df["has_thumbnail"]).sum()),
            "thumbnail_sizes": {
                f"{w}x{h}": int(cnt)
                for (w, h), cnt in df[df["has_thumbnail"]].groupby(["thumb_width", "thumb_height"]).size().items()
            },
            "missing_outcomes_after_cleaning": {
                col: int(df[col].isna().sum()) for col in OUTCOME_FIELDS if df[col].isna().sum() > 0
            },
        },
        "partition_summary": {
            "train": {
                "before_title_mask": len(train_raw),
                "removed_seen_title": 0,
                "retained": len(train_ret),
                "with_thumbnail": int(train_ret["has_thumbnail"].sum()),
            },
            "validation": {
                "before_title_mask": len(val_raw),
                "removed_seen_title": len(val_raw) - len(val_ret),
                "retained": len(val_ret),
                "with_thumbnail": int(val_ret["has_thumbnail"].sum()),
            },
            "test": {
                "before_title_mask": len(test_raw),
                "removed_seen_title": len(test_raw) - len(test_ret),
                "retained": len(test_ret),
                "with_thumbnail": int(test_ret["has_thumbnail"].sum()),
            },
        },
        "input_fields": INPUT_FIELDS,
        "outcome_fields": OUTCOME_FIELDS,
    }

    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()