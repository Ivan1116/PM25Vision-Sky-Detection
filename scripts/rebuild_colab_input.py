"""Rebuild the Colab input ZIP using the exact recorded membership.

Input must be the independently obtained Kaggle archive, containing train and
test directories with metadata.csv and images. No images are downloaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
SOURCE_SPLITS = ("train", "test")
BINS = [(0, 50), (51, 100), (101, 150), (151, 200), (201, 300), (301, 600)]
EXPECTED = {"train": 6507, "val": 1613, "test": 2903}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def class_id(bin_value: str) -> int:
    bounds = tuple(map(int, re.findall(r"\d+", bin_value)))
    if bounds not in BINS:
        raise ValueError(f"Unexpected AQI bin: {bin_value!r}")
    return BINS.index(bounds)


def md5(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def csv_bytes(rows: list[dict[str, str]]) -> bytes:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with io.StringIO(newline="") as buf:
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue().encode("utf-8-sig")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path,
                   default=Path(__file__).resolve().parents[1] / "data/split_membership.csv")
    p.add_argument("--output", type=Path, default=Path("PM25Vision_Colab.zip"))
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    manifest = read_rows(args.manifest)
    if Counter(r["split"] for r in manifest) != EXPECTED:
        raise RuntimeError("Manifest does not match the recorded split sizes.")
    if len({r["image_id"] for r in manifest}) != len(manifest):
        raise RuntimeError("Duplicate IDs in manifest.")
    index = defaultdict(list)
    for source in SOURCE_SPLITS:
        path = args.raw_root / source / "metadata.csv"
        for row in read_rows(path):
            index[source, row["image_id"].strip(), row["filename"]].append(row)

    rows = {split: [] for split in SPLITS}
    entries: list[tuple[Path, str]] = []
    station_splits = defaultdict(set)
    hash_splits = defaultdict(set)
    for rec in manifest:
        source, image_id, filename, split = (
            rec[k] for k in ("source_split", "image_id", "filename", "split")
        )
        if source not in SOURCE_SPLITS or Path(filename).name != filename:
            raise ValueError(f"Invalid manifest entry: {rec}")
        matches = index.get((source, image_id, filename), [])
        if not matches:
            raise FileNotFoundError(f"Metadata record missing: {source}/{filename}")
        # Never silently choose among conflicting records.
        signatures = {(r["station_id"], r["pm25"], r["pm25_bin"]) for r in matches}
        if len(signatures) != 1:
            raise ValueError(f"Ambiguous metadata for {source}/{filename}")
        row = dict(matches[0])
        if not row["station_id"].strip():
            raise ValueError(f"Missing station_id for {filename}")
        if (split == "test") != (source == "test"):
            raise ValueError("Official source test membership changed.")
        src = args.raw_root / source / "images" / filename
        if not src.is_file():
            raise FileNotFoundError(src)
        digest = md5(src)
        arcname = f"dataset/raw/archive/{source}/images/{filename}"
        row.update(class_id=str(class_id(row["pm25_bin"])), image_path=arcname,
                   split=split, md5=digest)
        float(row["pm25"])
        rows[split].append(row)
        entries.append((src, arcname))
        station_splits[row["station_id"]].add(split)
        hash_splits[digest].add(split)
    for name, groups in (("station", station_splits), ("MD5", hash_splits)):
        if any(len(splits) != 1 for splits in groups.values()):
            raise RuntimeError(f"Cross-split {name} overlap.")
    if len(hash_splits) != len(manifest):
        raise RuntimeError("Duplicate image content remains in selected archive.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED) as z:
            for i, (src, arcname) in enumerate(entries, start=1):
                z.write(src, arcname)
                if i % 1000 == 0:
                    print(f"Packed {i}/{len(entries)}")
            for split, values in rows.items():
                z.writestr(f"dataset/processed/{split}.csv", csv_bytes(values))
        with zipfile.ZipFile(temp) as z:
            if z.testzip() is not None:
                raise RuntimeError("ZIP integrity check failed.")
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print("Complete:", args.output.resolve())
    print({k: len(v) for k, v in rows.items()})


if __name__ == "__main__":
    main()
