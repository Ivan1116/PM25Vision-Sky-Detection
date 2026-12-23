
import csv
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
OUTPUT = ROOT / "dataset" / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)

with open(
    RESULTS / "dataset_manifest.csv",
    encoding="utf-8-sig"
) as f:
    records = list(csv.DictReader(f))

# Union-Find groups records with matching IDs or MD5
parent = list(range(len(records)))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    a = find(a)
    b = find(b)

    if a != b:
        parent[b] = a

for field in ["image_id", "md5"]:

    seen = {}

    for i, row in enumerate(records):

        key = row[field].strip()

        if not key:
            continue

        if key in seen:
            union(i, seen[key])
        else:
            seen[key] = i

groups = defaultdict(list)

for i in range(len(records)):
    groups[find(i)].append(i)

cleaned = []
audit = []
quarantined = []

def add_audit(index, group_id, action, reason):

    row = records[index]

    audit.append({
        "group_id": group_id,
        "action": action,
        "reason": reason,
        **row
    })

for group_id, indices in groups.items():

    group = [records[i] for i in indices]

    hashes = {
        row["md5"]
        for row in group
        if row["md5"]
    }

    targets = {
        float(row["pm25"])
        for row in group
        if row["pm25"]
    }

    classes = {
        row["class_id"]
        for row in group
    }

    # Check ambiguous or invalid groups
    reason = None

    if any(row["status"] != "OK" for row in group):

        reason = "VALIDATION_ERROR"

    elif len(hashes) > 1:

        reason = "IDENTITY_CONTENT_CONFLICT"

    elif len(targets) > 1 or len(classes) > 1:

        reason = "LABEL_CONFLICT"

    if reason:

        for i in indices:

            quarantined.append({
                "reason": reason,
                **records[i]
            })

            add_audit(
                i,
                group_id,
                "QUARANTINE",
                reason
            )

        continue

    # Preserve test samples before training duplicates
    ordered = sorted(
        indices,
        key=lambda i: (
            records[i]["split"] != "test",
            records[i]["image_path"],
            i
        )
    )

    keep = ordered[0]
    cleaned.append(records[keep])

    if len(indices) > 1:

        cross_split = (
            len({r["split"] for r in group}) > 1
        )

        reason = (
            "CROSS_SPLIT_DUPLICATE"
            if cross_split
            else "WITHIN_SPLIT_DUPLICATE"
        )

        add_audit(
            keep,
            group_id,
            "KEEP",
            reason
        )

        for i in ordered[1:]:

            add_audit(
                i,
                group_id,
                "REMOVE",
                reason
            )

# Confirm every retained image is unique
ids = [r["image_id"] for r in cleaned]
hashes = [r["md5"] for r in cleaned]

assert len(ids) == len(set(ids))
assert len(hashes) == len(set(hashes))

train = [
    r for r in cleaned
    if r["split"] == "train"
]

test = [
    r for r in cleaned
    if r["split"] == "test"
]

assert not (
    {r["md5"] for r in train}
    & {r["md5"] for r in test}
)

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

fields = list(records[0].keys())

save_csv(
    OUTPUT / "cleaned_manifest.csv",
    cleaned,
    fields
)

save_csv(
    RESULTS / "cleaning_audit.csv",
    audit,
    ["group_id", "action", "reason"] + fields
)

save_csv(
    RESULTS / "quarantined_records.csv",
    quarantined,
    ["reason"] + fields
)

print("\n========== Cleaning Results ==========")

print("Original records:", len(records))
print("Cleaned records:", len(cleaned))
print("Excluded records:", len(records) - len(cleaned))
print("Quarantined records:", len(quarantined))

for reason, count in Counter(
    r["reason"]
    for r in audit
    if r["action"] != "KEEP"
).items():

    print(f"{reason}: {count}")

print("\nCleaned train:", len(train))
print("Cleaned test:", len(test))

print("\nClass distribution:")

for class_id in range(6):

    n_train = sum(
        int(r["class_id"]) == class_id
        for r in train
    )

    n_test = sum(
        int(r["class_id"]) == class_id
        for r in test
    )

    print(
        f"Class {class_id}: "
        f"Train={n_train}, Test={n_test}"
    )

print("\nCross-split MD5 duplicates: 0")
print("Cross-split Image ID duplicates: 0")
print("Cleaning completed!")
