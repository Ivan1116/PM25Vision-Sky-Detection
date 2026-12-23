
import csv
import json
import numpy as np

from pathlib import Path
from collections import Counter
from itertools import combinations
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results"

SEED = 42
N_SPLITS = 5

with open(
    DATA / "cleaned_manifest.csv",
    encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

# Preserve the independent test set
pool = sorted(
    [r for r in rows if r["split"] == "train"],
    key=lambda r: r["image_id"]
)

test = [
    r for r in rows if r["split"] == "test"
]

y = np.array([
    int(r["class_id"]) for r in pool
])

groups = np.array([
    r["station_id"] for r in pool
])

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

total_counts = np.bincount(y, minlength=6)
target_ratio = 1 / N_SPLITS

best = None

# Choose the fold closest to the desired class distribution
for fold, (train_idx, val_idx) in enumerate(
    splitter.split(
        np.zeros((len(y), 1)),
        y,
        groups
    )
):

    val_counts = np.bincount(
        y[val_idx],
        minlength=6
    )

    train_counts = np.bincount(
        y[train_idx],
        minlength=6
    )

    if np.any(val_counts == 0):
        continue

    if np.any(train_counts == 0):
        continue

    class_error = np.mean(
        np.abs(
            val_counts / total_counts
            - target_ratio
        )
    )

    size_error = abs(
        len(val_idx) / len(pool)
        - target_ratio
    )

    score = float(class_error + size_error)

    if best is None or score < best[0]:

        best = (
            score,
            fold,
            train_idx,
            val_idx
        )

if best is None:
    raise RuntimeError("No valid split found.")

score, selected_fold, train_idx, val_idx = best

train = [pool[i] for i in train_idx]
val = [pool[i] for i in val_idx]

splits = {
    "train": train,
    "val": val,
    "test": test
}

# Check leakage between every pair of splits
for a, b in combinations(splits.keys(), 2):

    for field in [
        "station_id", "image_id", "md5"
    ]:

        overlap = (
            {r[field] for r in splits[a]}
            & {r[field] for r in splits[b]}
        )

        print(f"{a}-{b} {field} overlap: {len(overlap)}")

        assert not overlap, (
            f"Overlap found: {a}, {b}, {field}"
        )

# Save all three experimental splits
for name, records in splits.items():

    output = []

    for row in records:

        output.append({
            **row,
            "source_split": row["split"],
            "split": name
        })

    path = DATA / f"{name}.csv"

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(output[0].keys())
        )

        writer.writeheader()
        writer.writerows(output)

settings = {
    "seed": SEED,
    "method": "StratifiedGroupKFold",
    "group": "station_id",
    "n_splits": N_SPLITS,
    "selected_fold": selected_fold,
    "split_score": score
}

(RESULTS / "split_settings.json").write_text(
    json.dumps(settings, indent=2),
    encoding="utf-8"
)

print("\n========== Split Results ==========")

print("Selected fold:", selected_fold)

for name, records in splits.items():

    station_count = len({
        r["station_id"] for r in records
    })

    print(
        f"{name}: {len(records)} images, "
        f"{station_count} stations"
    )

print("\nClass distribution:")

for class_id in range(6):

    counts = [
        sum(
            int(r["class_id"]) == class_id
            for r in splits[name]
        )
        for name in ["train", "val", "test"]
    ]

    print(
        f"Class {class_id}: "
        f"Train={counts[0]}, "
        f"Val={counts[1]}, "
        f"Test={counts[2]}"
    )

assert sum(map(len, splits.values())) == len(rows)

print("\nTotal images:", len(rows))
print("All leakage checks passed!")
print("Split completed successfully!")
