
import csv
import math
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw" / "archive"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

CLASSES = {
    "0-50": 0,
    "51-100": 1,
    "101-150": 2,
    "151-200": 3,
    "201-300": 4,
    "301-600": 5
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".webp", ".bmp", ".tif", ".tiff"
}

records = []
issues = []

id_groups = defaultdict(list)
hash_groups = defaultdict(list)

stations = defaultdict(set)
station_days = defaultdict(set)

def calculate_md5(path):
    h = hashlib.md5()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)

    return h.hexdigest()

def aqi_to_class(value):
    for i, limit in enumerate(
        [50.4, 100.4, 150.4, 200.4, 300.4]
    ):
        if value <= limit:
            return i

    return 5

def save_csv(path, rows, fields):
    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

for split in ["train", "test"]:

    folder = RAW / split
    image_dir = folder / "images"
    metadata = folder / "metadata.csv"

    with open(
        metadata,
        encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))

    referenced = set()

    print(f"\nChecking {split}: {len(rows)} rows")

    for row in tqdm(rows, desc=split):

        problems = []

        image_id = row.get("image_id", "").strip()
        filename = row.get("filename", "").strip()

        station_id = row.get("station_id", "").strip()
        captured_at = row.get("captured_at", "").strip()

        path = image_dir / filename

        pm25_bin = (
            row.get("pm25_bin", "")
            .replace("–", "-")
            .replace("—", "-")
            .replace(" ", "")
            .strip()
        )

        class_id = CLASSES.get(pm25_bin)

        md5 = ""
        width = 0
        height = 0
        pm25 = None

        if not image_id:
            problems.append("MISSING_IMAGE_ID")

        if not station_id:
            problems.append("MISSING_STATION_ID")

        if not captured_at:
            problems.append("MISSING_CAPTURE_DATE")

        # Validate numeric AQI
        try:
            pm25 = float(row["pm25"])

            if not math.isfinite(pm25) or pm25 < 0:
                raise ValueError("Invalid AQI")

        except Exception:
            pm25 = None
            problems.append("INVALID_AQI")

        if class_id is None:
            problems.append("INVALID_CLASS")

        if (
            pm25 is not None
            and class_id is not None
            and aqi_to_class(pm25) != class_id
        ):
            problems.append("AQI_CLASS_MISMATCH")

        # Validate image
        if not filename or not path.is_file():

            problems.append("MISSING_IMAGE")

        else:

            referenced.add(path.resolve())

            try:
                md5 = calculate_md5(path)

                with Image.open(path) as img:
                    img.load()
                    width, height = img.size

            except Exception:
                problems.append("CORRUPTED_IMAGE")

        record = {
            "split": split,
            "image_id": image_id,
            "station_id": station_id,
            "captured_at": captured_at,
            "pm25": pm25,
            "pm25_bin": pm25_bin,
            "class_id": class_id,
            "image_path": path.relative_to(ROOT).as_posix(),
            "md5": md5,
            "width": width,
            "height": height,
            "status": ";".join(problems) or "OK"
        }

        records.append(record)

        if image_id:
            id_groups[image_id].append(record)

        if md5:
            hash_groups[md5].append(record)

        if station_id:
            stations[split].add(station_id)

            if captured_at:
                station_days[split].add(
                    (station_id, captured_at)
                )

        for problem in problems:
            issues.append({
                "split": split,
                "image_id": image_id,
                "filename": filename,
                "issue": problem
            })

    # Only inspect images/, not samples_by_bin/
    actual_images = {
        p.resolve()
        for p in image_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    }

    print(f"{split} physical images:", len(actual_images))

    print(
        f"{split} unreferenced images:",
        len(actual_images - referenced)
    )

# Detect repeated IDs and exact image duplicates
duplicate_rows = []

for kind, groups in [
    ("IMAGE_ID", id_groups),
    ("MD5", hash_groups)
]:

    repeated = {
        key: group
        for key, group in groups.items()
        if len(group) > 1
    }

    cross_split = {
        key: group
        for key, group in repeated.items()
        if len(set(r["split"] for r in group)) > 1
    }

    print(f"\n{kind} duplicate groups:", len(repeated))
    print(f"{kind} cross-split groups:", len(cross_split))

    for key, group in repeated.items():

        for r in group:

            duplicate_rows.append({
                "type": kind,
                "key": key,
                "cross_split": key in cross_split,
                "split": r["split"],
                "image_id": r["image_id"],
                "pm25": r["pm25"],
                "class_id": r["class_id"],
                "image_path": r["image_path"]
            })

save_csv(
    RESULTS / "dataset_manifest.csv",
    records,
    list(records[0].keys())
)

save_csv(
    RESULTS / "validation_issues.csv",
    issues,
    ["split", "image_id", "filename", "issue"]
)

save_csv(
    RESULTS / "duplicate_groups.csv",
    duplicate_rows,
    [
        "type", "key", "cross_split", "split",
        "image_id", "pm25", "class_id", "image_path"
    ]
)

overlap = stations["train"] & stations["test"]

day_overlap = (
    station_days["train"]
    & station_days["test"]
)

save_csv(
    RESULTS / "station_overlap.csv",
    [{"station_id": s} for s in sorted(overlap)],
    ["station_id"]
)

print("\n========== Validation Results ==========")

print("Total records:", len(records))

print(
    "Records without flagged issues:",
    sum(r["status"] == "OK" for r in records)
)

print("Total issues:", len(issues))

for issue, count in Counter(
    r["issue"] for r in issues
).items():
    print(f"{issue}: {count}")

print("Train stations:", len(stations["train"]))
print("Test stations:", len(stations["test"]))
print("Overlapping stations:", len(overlap))
print("Total unique stations:", len(
    stations["train"] | stations["test"]
))
print("Overlapping station-date pairs:", len(day_overlap))

print("\nReports saved to:", RESULTS)
print("Completed successfully!")
